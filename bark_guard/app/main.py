import json
import os
import queue
import subprocess
import sys
import threading
import time
import urllib.request

import imageio_ffmpeg
import numpy as np

from classifier import EDGES, HOP, OTHERS, RATE, WINDOW, Classifier, band_power, level_db
from features import FeatureLog
from logic import BarkClock, Loudness, SessionTimer, may_talk, other_sound
from spells import MOOD, REASON, WHO, Spells
from weather import WeatherEar

HERE = os.path.dirname(os.path.abspath(__file__))
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
OPTIONS = os.environ.get("BARK_OPTIONS", "/data/options.json")
DATA = os.environ.get("BARK_DATA", "/data")
API = os.environ.get("BARK_API", "http://supervisor/core/api")
SILENCE_TIMEOUT = 20
TALK_GAP, TEST_GAP, TALK_MAX = 600, 20, 10
LABELS = (*WHO, *MOOD, *REASON)
WEATHER = {"thunder": ("室外雷声", "mdi:weather-lightning"), "rain": ("室外雨声", "mdi:weather-pouring"),
           "wind": ("室外风声", "mdi:weather-windy"), "fireworks": ("室外烟花声", "mdi:firework")}


def log(*parts):
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


class HomeAssistant:
    """Posts states from its own thread, so a slow HA never stalls listening."""

    def __init__(self):
        self.q, self.failing = queue.Queue(maxsize=200), False
        threading.Thread(target=self.run, daemon=True).start()

    def post(self, entity, state, **attributes):
        try:
            self.q.put_nowait((entity, state, attributes))
        except queue.Full:
            pass

    def run(self):
        while True:
            entity, state, attributes = self.q.get()
            body = json.dumps({"state": state, "attributes": attributes}).encode()
            request = urllib.request.Request(f"{API}/states/{entity}", body, {
                "Authorization": f"Bearer {os.environ.get('SUPERVISOR_TOKEN', '')}",
                "Content-Type": "application/json"})
            try:
                urllib.request.urlopen(request, timeout=10).close()
                self.failing = False
            except Exception as err:
                if not self.failing:
                    log("cannot reach Home Assistant:", type(err).__name__)
                self.failing = True


class Speaker:
    def __init__(self, opt, ha):
        self.opt, self.ha, self.last, self.muted_until = opt, ha, None, 0.0
        self.lock = threading.Lock()

    def play(self, path, min_gap):
        with self.lock:
            result = self._play(path, min_gap)
        log("speaker:", result)
        self.ha.post("sensor.bark_guard_speaker", result, friendly_name="后院放音结果",
                     icon="mdi:bullhorn", at=time.strftime("%Y-%m-%d %H:%M:%S"))

    def _play(self, path, min_gap):
        now = time.time()
        if not (self.opt.get("camera_code") and self.opt.get("camera_host")):
            return "no_camera_code"
        why = may_talk(now, time.localtime(now).tm_hour, self.last, min_gap)
        if why:
            return why
        if not os.path.isfile(path):
            return "no_recording"
        aac = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-t", str(TALK_MAX), "-vn", "-ac", "1",
                              "-ar", str(RATE), "-c:a", "aac", "-b:a", "32k", "-f", "adts", "-"],
                             capture_output=True, timeout=30).stdout
        if not aac:
            return "bad_recording"
        self.last = now
        # Our own sound must not count as barking.
        self.muted_until = now + TALK_MAX + 25
        env = {"PATH": os.environ["PATH"], "TALK_HOST": self.opt["camera_host"],
               "TALK_CODE": self.opt["camera_code"]}
        try:
            run = subprocess.run(["node", os.path.join(HERE, "say.js")], input=aac, env=env,
                                 capture_output=True, timeout=TALK_MAX + 20)
            result = run.stdout.decode().strip() or "error"
        except subprocess.TimeoutExpired:
            result = "timeout"
        self.muted_until = time.time() + 2
        return result


def commands(speaker, opt, guard):
    """hassio.addon_stdin writes one JSON value per line."""
    for line in sys.stdin:
        try:
            value = json.loads(line)
            command = value.get("command") if isinstance(value, dict) else value
        except ValueError:
            continue
        if command == "say":
            speaker.play(opt["recording"], TALK_GAP)
        elif command == "test":
            speaker.play(os.path.join(HERE, "talk/chime.wav"), TEST_GAP)
        elif command == "label" and value.get("who") in LABELS:
            log("label:", guard.label(value))


def pcm_windows(url):
    """Yield (end time, window). Ends when the stream stops or goes quiet for too long."""
    proc = subprocess.Popen([FFMPEG, "-v", "error", "-nostdin", "-rw_timeout", str(SILENCE_TIMEOUT * 10**6),
                             "-i", url, "-vn", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
    try:
        buf, clock = np.zeros(0, np.float32), None
        while True:
            raw = proc.stdout.read(HOP * 4)
            if len(raw) < HOP * 4:
                return
            now = time.time()
            # Follow the sample count, so a burst of buffered audio keeps its real length.
            clock = now if clock is None or abs(clock + HOP / RATE - now) > 5 else clock + HOP / RATE
            buf = np.concatenate([buf, np.frombuffer(raw, np.float32)])[-WINDOW:]
            if len(buf) == WINDOW:
                yield clock, buf
    finally:
        proc.kill()
        proc.wait()


class Camera:
    def __init__(self, name, url, threshold, folder):
        self.name, self.url, self.threshold = name, url, threshold
        self.features = FeatureLog(os.path.join(DATA, folder))
        self.others = {k: FeatureLog(os.path.join(DATA, folder.replace("barks", k))) for k in OTHERS}
        self.up, self.windows = None, 0


class Guard:
    def __init__(self, opt, ha, speaker, classifier, cameras):
        self.opt, self.ha, self.speaker, self.model, self.cameras = opt, ha, speaker, classifier, cameras
        self.clock = BarkClock(opt["merge_gap_seconds"])
        self.session = SessionTimer(opt.get("pause_seconds", 60), opt.get("clear_seconds", 300))
        self.loudness, self.last_db, self.counted, self.faint = Loudness(), {}, 0, 0
        self.sent, self.sent_at = None, 0.0
        self.spells = Spells(DATA)
        self.ear = WeatherEar(os.path.join(DATA, "weather"))
        self.limits = {"whine": opt.get("whine_threshold", 0.15), "yip": 0.2, "howl": 0.3, "growl": 0.4}
        self.lock = threading.Lock()

    def listen(self, camera):
        """Runs for ever in the camera's own thread."""
        wait = 5
        while True:
            started = camera.windows
            for t, wave in pcm_windows(camera.url):
                if camera.up is not True:
                    log(camera.name, "listening")
                    camera.up = True
                self.hear(camera, t, wave)
            if camera.up is not False:
                log(camera.name, "no audio, retrying")
                camera.up = False
            with self.lock:
                self.report(time.time())
            wait = 5 if camera.windows - started > 60 else min(wait * 2, 60)
            time.sleep(wait)

    def hear(self, camera, t, wave):
        level = level_db(wave)
        with self.lock:
            camera.windows += 1
            self.loudness.level(camera.name, t, level)
            if t >= self.speaker.muted_until:
                score = self.model.score(wave)
                self.ear.add(camera.name, t, self.model.weather_scores(), level,
                             self.model.everything(), band_power(wave), self.model.wildlife_score())
                if score >= camera.threshold:
                    camera.features.add(t, score, level, self.model.embedding())
                    self.loudness.bark(t - WINDOW / RATE, t)
                    self.sound("bark", t, level)
                else:
                    kind, score = other_sound(self.model.other_scores(), self.limits)
                    if kind:
                        camera.others[kind].add(t, score, level, self.model.embedding())
                        self.sound(kind, t, level)
            self.report(time.time())

    def sound(self, kind, t, level):
        self.spells.settle(t)
        self.spells.add(kind, t - WINDOW / RATE, t, level)

    def count(self, now):
        """Both cameras feed one clock and one timer, so overlaps count once."""
        for start, end, peaks in self.loudness.settled(now):
            self.last_db = {f"{camera}_db": round(db, 1) for camera, db in peaks.items()}
            if max(peaks.values(), default=0) < self.opt.get("loud_db", -35):
                self.faint += 1
                continue
            self.counted += 1
            self.clock.add(start, end)
            self.session.add(start, end)

    def logs(self):
        return [log for c in self.cameras for log in (c.features, *c.others.values())]

    def label(self, value):
        """Three ways to say which sounds: a line of the HA list ("spell"), a time span
        ("begin" and "end"), or neither for the latest spell of barking (notification buttons)."""
        with self.lock:
            now, who, session = time.time(), value["who"], self.session
            self.spells.settle(now)
            if value.get("spell"):
                found = self.spells.find(value["spell"])
                if found is None:
                    return "no_such_spell"
                spans = [(found.begin, found.end)]
            elif "begin" in value:
                try:
                    begin, end = float(value["begin"]), float(value["end"])
                except (KeyError, TypeError, ValueError):
                    return "bad_time"
                if not 0 <= end - begin <= 3600:
                    return "bad_time"
                spans = self.spells.inside(begin, end) or [(begin, end)]
            elif session.last is None or now - session.last > 1800:
                return "nothing_recent"
            else:
                self.spells.close()
                begin, end = session.begin, session.last
                spans = self.spells.inside(begin, end) or [(begin, end)]
            kept = sum(self.spells.label(who, begin, end, self.logs()) for begin, end in spans)
            self.sent = None
            self.report(now)
            return f"{who}, {len(spans)} spells, {kept} new rows"

    def weather(self, now):
        """One reading a minute, only for looking at: nothing here notifies or controls."""
        minute = self.ear.finished(now)
        if minute is None:
            return
        for kind, (label, icon) in WEATHER.items():
            self.ha.post(f"sensor.weather_sound_{kind}", max(minute[kind].values()), friendly_name=label,
                         unit_of_measurement="%", state_class="measurement", icon=icon, **minute[kind],
                         **{f"{camera}_db": db for camera, db in minute["db"].items()})
        self.ha.post("sensor.weather_sound_level", max(minute["db"].values()), friendly_name="室外声音响度",
                     unit_of_measurement="dB", state_class="measurement", icon="mdi:volume-high",
                     band_edges_hz=list(EDGES), **minute["db"], **self.ear.heard(self.model.labels))
        # The back yard alone, as sensors, so Home Assistant keeps their history for telling rain from wildlife and wind.
        if "back" in minute["db"]:
            low, high, wildlife = self.ear.shape("back")
            for name, value, label, unit, icon in (
                    ("level", minute["db"]["back"], "后院响度", "dB", "mdi:volume-high"),
                    ("low", low, "后院低音响度", "dB", "mdi:volume-medium"),
                    ("high", high, "后院高音响度", "dB", "mdi:volume-medium"),
                    ("wildlife", wildlife, "后院虫鸟声", "%", "mdi:bird")):
                self.ha.post(f"sensor.back_yard_sound_{name}", value, friendly_name=label,
                             unit_of_measurement=unit, state_class="measurement", icon=icon)

    def report(self, now):
        self.weather(now)
        self.count(now)
        self.spells.settle(now)
        sounds, listing = self.spells.counts(now), self.spells.listing()
        listening = "on" if all(c.up for c in self.cameras) else "off"
        barking = "on" if self.clock.active(now - Loudness.WAIT) else "off"
        hour = round(self.clock.total(now, 3600) / 60, 1)
        half = round(self.clock.total(now, 1800) / 60, 1)
        spell = round(self.session.value(now) / 60, 1)
        # The timed resend brings the entities back after HA restarts.
        newest = listing[0]["text"] if listing else "none"
        state = (listening, barking, newest, hour, half, spell, self.counted, self.faint, sounds)
        changed = self.sent is None or state[:3] != self.sent[:3]
        if not changed and now - self.sent_at < (15 if state != self.sent else 300):
            return
        self.sent, self.sent_at = state, now
        self.ha.post("binary_sensor.bark_guard_listening", listening, friendly_name="狗叫检测在听",
                     device_class="connectivity", **{c.name: bool(c.up) for c in self.cameras})
        self.ha.post("binary_sensor.back_yard_barking", barking, friendly_name="狗叫", device_class="sound",
                     counted=self.counted, faint=self.faint, **self.last_db)
        samples, days, reasons = self.spells.samples()
        week = self.spells.week(now)
        self.ha.post("sensor.bark_guard_week", week["whine"], friendly_name="近 7 天哼唧", unit_of_measurement="阵",
                     icon="mdi:calendar-week", **week)
        self.ha.post("sensor.bark_guard_last_spell", newest, friendly_name="狗声 最近一阵", icon="mdi:dog",
                     spells=listing)
        self.ha.post("sensor.back_yard_whine_today", sounds["whine"], friendly_name="今天哼唧",
                     unit_of_measurement="次", icon="mdi:dog-side", bark=sounds["bark"], yip=sounds["yip"],
                     howl=sounds["howl"], growl=sounds["growl"])
        self.ha.post("sensor.bark_guard_samples", samples["mine"] + samples["neighbour"],
                     friendly_name="狗声 已标样本", unit_of_measurement="阵", icon="mdi:label-multiple",
                     **samples, **reasons, **{f"{who}_days": n for who, n in days.items()})
        for name, value, label in (("session", spell, "本次计时"), ("60min", hour, "一小时累计"),
                                   ("30min", half, "30 分钟累计")):
            self.ha.post(f"sensor.back_yard_bark_{name}", value, friendly_name=f"狗叫 {label}",
                         unit_of_measurement="min", state_class="measurement", icon="mdi:dog")


def main():
    with open(OPTIONS) as f:
        opt = json.load(f)
    ha = HomeAssistant()
    speaker = Speaker(opt, ha)
    classifier = Classifier(os.path.join(HERE, "models/yamnet.tflite"))
    began = time.time()
    for _ in range(20):
        classifier.score(np.zeros(WINDOW, np.float32))
    log(f"model ready, {(time.time() - began) * 50:.0f} ms per window")
    cameras = [Camera("back", opt["stream_url"], opt["bark_threshold"], "barks")]
    if opt.get("front_url"):
        cameras.append(Camera("front", opt["front_url"], opt.get("front_threshold", 0.4), "barks_front"))
    guard = Guard(opt, ha, speaker, classifier, cameras)
    log(f"{len(guard.spells.labels)} labels, {guard.spells.keep_labelled(guard.logs())} new rows kept")
    threading.Thread(target=commands, args=(speaker, opt, guard), daemon=True).start()
    for camera in cameras[1:]:
        threading.Thread(target=guard.listen, args=(camera,), daemon=True).start()
    guard.listen(cameras[0])


if __name__ == "__main__":
    main()

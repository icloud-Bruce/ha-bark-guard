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

from classifier import HOP, RATE, WINDOW, Classifier, level_db
from features import FeatureLog
from logic import BarkClock, Locator, SessionTimer, may_talk

HERE = os.path.dirname(os.path.abspath(__file__))
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
OPTIONS = os.environ.get("BARK_OPTIONS", "/data/options.json")
DATA = os.environ.get("BARK_DATA", "/data")
API = os.environ.get("BARK_API", "http://supervisor/core/api")
SILENCE_TIMEOUT = 20
TALK_GAP, TEST_GAP, TALK_MAX = 600, 20, 10
LABELS = ("mine", "neighbour", "not_dog")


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
            log("label:", guard.label(value["who"]))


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
        self.up, self.windows, self.level, self.barks = None, 0, None, 0


class Guard:
    def __init__(self, opt, ha, speaker, classifier, cameras):
        self.opt, self.ha, self.speaker, self.model, self.cameras = opt, ha, speaker, classifier, cameras
        self.clock = BarkClock(opt["merge_gap_seconds"])
        self.session = SessionTimer(opt.get("pause_seconds", 60), opt.get("clear_seconds", 300))
        self.places = Locator()
        self.sent, self.sent_at = None, 0.0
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
            self.places.level(camera.name, t, level)
            if t >= self.speaker.muted_until:
                score = self.model.score(wave)
                if score >= camera.threshold:
                    camera.features.add(t, score, level, self.model.embedding())
                    if level >= self.opt["min_level_db"]:
                        camera.level, camera.barks = round(level, 1), camera.barks + 1
                        # Both cameras feed one clock and one timer: overlaps count once.
                        self.clock.add(t - WINDOW / RATE, t)
                        if self.session.add(t - WINDOW / RATE, t):
                            self.places.new_spell()
                        self.places.bark(t)
            self.report(time.time())

    def label(self, who):
        """Say whose barking the latest spell was. Joined later with barks*/ by time."""
        with self.lock:
            now, spell = time.time(), self.session
            if spell.last is None or now - spell.last > 1800:
                return "nothing_recent"
            with open(os.path.join(DATA, "labels.csv"), "a") as f:
                f.write(f"{now:.0f},{who},{spell.begin:.1f},{spell.last:.1f},{self.places.guess(now)}\n")
            return who

    def report(self, now):
        listening = "on" if all(c.up for c in self.cameras) else "off"
        barking = "on" if self.clock.active(now) else "off"
        hour = round(self.clock.total(now, 3600) / 60, 1)
        half = round(self.clock.total(now, 1800) / 60, 1)
        spell = round(self.session.value(now) / 60, 1)
        place = self.places.guess(now) if spell or barking == "on" else "none"
        # The timed resend brings the entities back after HA restarts.
        state = (listening, barking, hour, half, spell, place)
        changed = self.sent is None or state[:2] != self.sent[:2]
        if not changed and now - self.sent_at < (15 if state != self.sent else 300):
            return
        self.sent, self.sent_at = state, now
        self.ha.post("binary_sensor.bark_guard_listening", listening, friendly_name="狗叫检测在听",
                     device_class="connectivity", **{c.name: bool(c.up) for c in self.cameras})
        self.ha.post("binary_sensor.back_yard_barking", barking, friendly_name="狗叫", device_class="sound",
                     **{f"{c.name}_level_db": c.level for c in self.cameras},
                     **{f"{c.name}_heard": c.barks for c in self.cameras})
        self.ha.post("sensor.back_yard_bark_place", place, friendly_name="狗叫大概位置", icon="mdi:map-marker",
                     **self.places.levels(now))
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
    threading.Thread(target=commands, args=(speaker, opt, guard), daemon=True).start()
    for camera in cameras[1:]:
        threading.Thread(target=guard.listen, args=(camera,), daemon=True).start()
    guard.listen(cameras[0])


if __name__ == "__main__":
    main()

# Bark Guard 狗叫检测

从 go2rtc 取前后院摄像头的声音，用 YAMNet 识别狗叫，把累计时长报给 Home Assistant。

- **不保存录音。** 每声狗叫只存时间、分数、响度和 1024 个特征数值（每天最多 2000 条，保留 30 天），用来以后分辨是哪只狗。
- 命令（`hassio.addon_stdin` 的 `input`）：`{"command":"test"}` 放提示音；`{"command":"say"}` 放录音（间隔 ≥10 分钟，22:00–07:00 不放）；`{"command":"label","who":"mine|neighbour|not_dog"}` 标记最近一次（半小时内）是谁在叫；加 `"spell":"<列表里的一行>"` 标那一阵，或加 `"begin"`、`"end"`（epoch 秒）标一段时间。`who` 也可以是情境：`affection|want_out|want_food_play|alone|discomfort|unsure`，或叫的原因：`stranger|passing_dog|commanded|other_reason`（`commanded` 不计入自然叫声样本）。标过的特征另存，不受 30 天限制。
- 哼唧、尖叫、嚎叫、低吼也记次数和特征（`whine_threshold` 可调），不计入狗叫时长。相隔 20 秒以内算同一阵，最近 10 阵在 `sensor.bark_guard_last_spell`。
- 本次计时 `sensor.back_yard_bark_session`（分钟）：安静不超过 `pause_seconds` 就继续计，更久就暂停，满 `clear_seconds` 清零。
- 两个摄像头共用一个计时，同一声只算一次。`front_url` 留空就只听后院。每声取两边较响的峰值，低于 `loud_db` 的当作远处的狗，不计时、只存特征。
- 雷、雨、风、烟花声：每分钟一个 0–100 的分数（`sensor.weather_sound_*`；雷和烟花取最响的一秒，雨和风取平均），每分钟数值存 60 天，不存录音。只记录，分数不是毫米或 km/h。`sensor.weather_sound_level` 是响度，属性里有每个摄像头这一分钟最像的 5 种声音和各频段响度，用来查为什么认不出。后院另有 `sensor.back_yard_sound_level`、`_low`（60–500 Hz）、`_high`（2–7.5 kHz）和 `_wildlife`（虫、鸟、蛙声 0–100），用来比较下雨、虫鸟和风的差别。
- 放音要在设置里填摄像头地址和验证码；留空就不会放音。
- 需要支持 AVX 的 CPU。

构建时按固定版本下载并校验：Google YAMNet 模型（经 Bugarrun/rtsp-bark-detector-addon）、[Poliuk/ezviz-local](https://github.com/Poliuk/ezviz-local) 的本地对讲代码（Apache-2.0，移植自 pyEzvizApi）。

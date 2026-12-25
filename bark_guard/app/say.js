'use strict';
// Reads ADTS AAC on stdin and plays it once on the camera. Prints one word.
const { openTalk, adtsSplitter } = require('./talk/talk');
const chunks = [];
process.stdin.on('data', (c) => chunks.push(c)).on('end', async () => {
  const frames = adtsSplitter()(Buffer.concat(chunks));
  let talk;
  try {
    talk = await openTalk({ host: process.env.TALK_HOST, port: Number(process.env.TALK_PORT || 8000), password: process.env.TALK_CODE });
    talk.on('close', () => {});
    const start = performance.now();
    for (let i = 0; i < frames.length; i++) {
      const due = start + i * 64 - performance.now();
      if (due > 0) await new Promise((r) => setTimeout(r, due));
      talk.sendFrame(frames[i]);
    }
    await new Promise((r) => setTimeout(r, 500));
    await talk.close();
    console.log('sent');
  } catch (err) {
    // Only the code: messages may carry connection details.
    console.log(`failed_${err.code || 'error'}`);
    if (talk) await talk.close();
    process.exitCode = 1;
  }
});

# A local Cluebell walkthrough

Use fictional details throughout. Run `./run demo` after [setup](README.md#run-locally) and open [the console](http://127.0.0.1:8765). Keep the tab active. This exercise uses a browser and simulated phone audio.

## Hear the correction

Select **Play sample call**. The synthetic caller reports a black backpack, describes a star and then changes the clue to a moon at the library. Watch the pattern change on the receipt. Listen for the read-back, the caller's confirmation and the same reference spoken twice. The reference only locates a report for staff.

## Change the question

Choose **Try it yourself**. Type “black backpack” and listen for a question about the pattern. Send “actually blue” and listen for a question about the location. In the fictional inventory, the black bags have three patterns and the blue bags share one. The location separates the blue bags.

## Interrupt the read-back

Start a fresh session. Send “black backpack moon library”. While the read-back is playing, send “yes”. The assistant should ask you to wait and repeat the description. Your desk reference stays blank until you confirm after playback ends.

## Reopen one clue

In a fresh session, type “black backpack star library” and wait for the summary. Type “I want to change the color”. The color row is highlighted and the old value is cleared and the reference stays blank. Type “blue”, wait for the new read-back, then type “yes”. The updated description can identify the fictional blue backpack at the library. You can also try “I want to change the location”, “the pattern is wrong” or “change where I last had it”. Answer the new question with a location or pattern as appropriate.

To withdraw instead of correcting, type “I don't consent” while the summary is being read back. The call ends without saving. “I changed my mind, it's blue” is treated as a color correction and still requires confirmation.

## Check what staff would receive

In a second terminal from the project directory, try an unmatched description. This uses an independent in-memory desk and simulates completed playback.

```bash
.venv/bin/python - <<'PY'
from desk import Call, Desk
desk = Desk()
call = Call(desk)
print(call.respond("purple backpack heart library"))
print(call.respond("yes"))
print(desk.read(call.ref))
desk.close()
PY
```

The record should show `possible` as `None` and `status` as `needs staff verification`. The browser shows only the caller's description and reference. It has no connection to this second desk.

For the full local protocol check, stop the demo with Ctrl+C and run `./run replay`. Inspect `artifacts/replay.json` for the corrected case and `artifacts/loopback.wav` for the speech exchange. These files come from a separate simulated call.

## Withdraw a report

Start a fresh call with **Try it yourself**. Type “black backpack moon library” and wait for the summary. Type “no, do not send it”. The call should end without a desk reference. Cancelling before confirmation leaves no report. Once you have received a reference, contact staff to change the report.

## Try the microphone controls

In a fresh call, choose **Turn mic on**. You can still type while the browser asks for permission. Choose **Cancel mic** to withdraw the request inside Cluebell. If your browser keeps showing its own prompt, dismiss it there too. You can also deny permission and continue typing. Use fictional details throughout.

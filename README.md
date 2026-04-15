# Virtual Paint Studio

This project turns the original OpenCV desktop prototype into a small local web application.
It serves a browser dashboard, streams the processed webcam feed, and uses a debounced hand-gesture command set.

## Gesture Commands

The app uses a MediaPipe-style gesture vocabulary:

- `Pointing_Up`: draw with the active tool
- `Open_Palm`: erase
- `Victory`: cycle tools
- `Thumb_Up`: cycle colors
- `Thumb_Down`: clear the canvas
- `ILoveYou`: increase brush size
- `Closed_Fist`: decrease brush size

## Run Locally

1. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

2. Start the local server:

   ```powershell
   python virtual_paint.py
   ```

3. Open `http://127.0.0.1:5000` in your browser.

## Notes

- The camera feed is processed on the server and streamed to the browser.
- Gesture execution is debounced to reduce accidental command repeats.
- Zoom has been removed from the interaction model.

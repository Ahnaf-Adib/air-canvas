# Air Canvas

Air Canvas lets you draw in the air with your finger. Your webcam tracks your hand and the app turns the movement of your index finger into strokes on the screen. You can draw on a blank white sheet or straight on top of the live camera view.

It is written in Python and uses OpenCV for the camera and window and MediaPipe for hand tracking.

## Features

- Two modes: a blank white canvas or drawing over your webcam
- Hand tracking with a skeleton drawn over your hand
- Smooth strokes even when your hand moves quickly
- Four ink colours: red, green, blue and black
- Eraser that grows and shrinks with the gap between your fingers
- Floating toolbar for home, colours, clear and save
- Hold to select so buttons are not pressed by accident
- Small camera preview in the corner while you draw on the blank canvas
- Light and dark theme
- Short tutorial the first time you open a canvas
- Saves your drawing as a PNG image
- Opens as a maximised window and redraws at the window's real size so it stays sharp

## Controls

### Hand gestures

| Gesture | Action |
| --- | --- |
| Index finger up | Draw |
| Index and middle fingers up | Erase |
| Fold your index finger | Move without drawing |
| Thumbs up | Close the tutorial |

### Toolbar

Point at a button with your index finger.

- Colours and Save work as soon as you point at them.
- Home, Clear and the theme button need you to hold your finger on them for a moment. A ring around your fingertip shows the progress.

### Keyboard (only if needed)

The app is meant to be used with your hand. These keys are a backup for when the camera is not working or not switched on.

| Key | Action |
| --- | --- |
| S | Save the drawing |
| C | Clear the canvas |
| H | Go back to the home screen |
| T | Switch between light and dark theme |
| 1 | Open the blank canvas (home screen) |
| 2 | Open the camera canvas (home screen) |
| R | Retry the camera after an error |
| Esc | Quit |

## Requirements

- Windows 10 or 11 (this is what the project was built and tested on)
- Python 3.10 or newer
- A webcam
- An internet connection the first time you run it

The Python packages are listed in `requirements.txt`:

- opencv-python
- mediapipe
- numpy
- pillow

## Installation

1. Install Python from [python.org](https://www.python.org/downloads/). Tick "Add Python to PATH" during setup.

2. Download this project. Either click **Code** and then **Download ZIP** on this page and unzip it, or use Git:

   ```
   git clone https://github.com/Ahnaf-Adib/air-canvas.git
   ```

3. Open a terminal in the project folder:

   ```
   cd air-canvas
   ```

4. Install the packages:

   ```
   pip install -r requirements.txt
   ```

## Running the project

```
python air_canvas.py
```

The first time you run it the app downloads the MediaPipe hand tracking model (about 8 MB) into the project folder. After that it works offline.

On the home screen point at **Blank canvas** or **Draw on camera** and hold your finger there to open it. Saved drawings are written to the project folder as `drawing_1.png`, `drawing_2.png` and so on.

If the camera does not start, close any other app that is using it. Then check that desktop apps are allowed to use the camera in Windows Settings under Privacy and Camera.

## How it works

1. A background thread reads frames from the webcam and keeps only the newest one.
2. A second thread flips the frame like a mirror and passes it to the MediaPipe Hand Landmarker. This finds 21 points on your hand.
3. The fingertip position is smoothed with a One Euro filter. This removes jitter when your hand is still but keeps up when it moves fast.
4. The gesture is worked out by checking which fingers are stretched out compared to the wrist.
5. When drawing, the points are joined with curves so the lines stay smooth.
6. The main thread draws the interface at 60 frames per second, separate from the camera's own frame rate.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

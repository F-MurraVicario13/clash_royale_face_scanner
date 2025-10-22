# Clash Royale Emote Detector

A real-time facial expression and hand gesture recognition system that detects your emotions and displays corresponding Clash Royale emotes with audio feedback.

## Overview

This project uses MediaPipe for face mesh and hand tracking to recognize facial expressions and hand gestures. When an expression or gesture is detected, it displays the matching Clash Royale emote image and plays the corresponding sound effect.

## Features

- Real-time facial expression detection
- Hand gesture recognition (thumbs up/down)
- Animated GIF support for emotes
- Audio playback synchronized with emote changes
- Smooth emote transitions with detection smoothing
- Support for multiple emote types

## Detected Emotes

- **Happy/Laughing** - Smile detection
- **Angry** - Furrowed eyebrows
- **Crying** - Open mouth without smile
- **Yawn** - Mouth wide open
- **Thumbs Up** - Hand gesture
- **Thumbs Down** - Hand gesture with animated pig twerk GIF

## Requirements

- Python 3.7+
- Webcam

## Installation

Install the required dependencies:

```bash
pip install opencv-python mediapipe numpy pygame imageio
```

## Project Structure

```
CLASH_ROYALE_SCANNER/
├── clash_royale.py
├── audio/
│   ├── king_laughter_01.ogg
│   ├── king_mad_01.ogg
│   ├── Emotes_1 - King_king_crying_01.ogg
│   ├── Emotes_1 - King_king_congrats_thumbs_up01.ogg
│   ├── clash-royale-hog-twerk-emote-thumbs-down.mp3
│   └── Emotes_6_yamn.wav
└── image/
    ├── Laugh.png
    ├── Angry.png
    ├── Crying.png
    ├── Thumbs.png
    ├── clash-royale-pig-twerk.gif
    └── Yawn.png
```

## Usage

Run the application:

```bash
python clash_royale.py
```

The webcam feed will open in a new window. Make different facial expressions or hand gestures to trigger the emotes.

Press 'q' to quit the application.

## How It Works

The system uses MediaPipe's Face Mesh and Hand tracking models to detect 478 facial landmarks and 21 hand landmarks per hand. These landmarks are analyzed to determine:

- Mouth width-to-height ratio for smile detection
- Eyebrow position for angry expressions
- Mouth opening for yawning and crying
- Eye squinting for intense laughter
- Thumb and finger positions for hand gestures

Detection smoothing is applied to prevent rapid flickering between emotes. An emote must be detected consistently across multiple frames before switching.

## Technical Details

- Face detection using MediaPipe Face Mesh (478 landmarks)
- Hand detection using MediaPipe Hands (21 landmarks per hand)
- Audio playback with pygame.mixer
- GIF animation support via imageio
- Alpha channel image overlay for transparent PNGs
- 1-second cooldown between audio plays to prevent spam

## Customization

You can adjust detection sensitivity by modifying the threshold values in the detection functions:

- `detect_smile()` - Mouth width/height ratio threshold
- `detect_yawn()` - Mouth height threshold
- `detect_eyebrows_furrowed()` - Eyebrow distance threshold
- `detect_eyes_squinting()` - Eye height threshold

Sound cooldown can be adjusted via the `sound_cooldown` parameter in the constructor.

## Troubleshooting

If you encounter the objc class implementation warnings on macOS, these are harmless conflicts between OpenCV and MediaPipe libraries and can be safely ignored.

If the camera doesn't open, try changing the camera index in the code from 0 to 1 or 2.

Make sure your terminal or IDE has camera permissions enabled in System Preferences.

## License

This project is for educational purposes.
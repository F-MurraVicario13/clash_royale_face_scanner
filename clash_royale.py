import os
import warnings
warnings.filterwarnings('ignore')
os.environ['OBJC_DISABLE_INITIALIZE_FORK_SAFETY'] = 'YES'

import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import time
import pygame

class ClashRoyaleEmoteDetector:
    def __init__(self):
        # Initialize MediaPipe
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Initialize face mesh and hands
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        self.hands = self.mp_hands.Hands(
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Initialize pygame for audio
        pygame.mixer.init()
        
        # Load emote images and audio
        self.emote_images = {}
        self.emote_gifs = {}
        self.emote_sounds = {}
        self.load_assets()
        
        # GIF playback
        self.gif_frame_index = 0
        self.gif_last_update = time.time()
        self.gif_frame_delay = 0.05  # 50ms between frames
        
        # Emote state
        self.current_emote = "Neutral"
        self.last_emote = "Neutral"
        self.emote_time = time.time()
        self.emote_history = deque(maxlen=5)
        self.last_sound_time = 0
        self.sound_cooldown = 1.0  # Minimum seconds between sounds
        
        # Emote mapping for images - maps detected emotes to image file keys
        self.emote_map = {
            "Happy": "Laugh",
            "Laughing": "Laugh",
            "King Laugh": "Laugh",
            "Angry": "Angry",
            "Crying": "Crying",
            "Thumbs Up": "Thumbs Up",
            "Thumbs Down": "Thumbs Down",
            "Yawn": "Yawn"
        }
        
    def load_assets(self):
        """Load emote images and sounds"""
        # Image paths
        image_files = {
            "Laugh": "image/Laugh.png",
            "Angry": "image/Angry.png",
            "Crying": "image/Crying.png",
            "Thumbs Up": "image/Thumbs.png",
            "Thumbs Down": "image/pig_twerk.jpeg",
            "Yawn": "image/Yawn.png"
        }
        
        # Audio paths
        audio_files = {
            "Laugh": "audio/king_laughter_01.ogg",
            "Angry": "audio/king_mad_01.ogg",
            "Crying": "audio/Emotes_1 - King_king_crying_01.ogg",
            "Thumbs Up": "audio/Emotes_1 - King_king_congrats_thumbs_up01.ogg",
            "Thumbs Down": "audio/clash-royale-hog-twerk-emote-thumbs-down.mp3",
            "Yawn": "audio/Emotes_6_yamn.wav"
        }
        
        # Load images and GIFs
        for emote, path in image_files.items():
            if os.path.exists(path):
                if path.endswith('.gif'):
                    # Load GIF frames
                    try:
                        import imageio
                        gif_frames = imageio.mimread(path)
                        # Convert to OpenCV format and resize
                        cv_frames = []
                        for frame in gif_frames:
                            # Convert RGB to BGRA
                            frame_bgra = cv2.cvtColor(frame, cv2.COLOR_RGB2BGRA)
                            frame_resized = cv2.resize(frame_bgra, (200, 200))
                            cv_frames.append(frame_resized)
                        self.emote_gifs[emote] = cv_frames
                        print(f"Loaded GIF: {emote} ({len(cv_frames)} frames)")
                    except ImportError:
                        print("imageio not installed. Install with: pip install imageio")
                        print(f"Skipping GIF: {path}")
                    except Exception as e:
                        print(f"Failed to load GIF {path}: {e}")
                else:
                    # Load static image
                    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
                    if img is not None:
                        # Resize to consistent size (200x200)
                        img = cv2.resize(img, (200, 200))
                        self.emote_images[emote] = img
                        print(f"Loaded image: {emote}")
                    else:
                        print(f"Failed to load image: {path}")
            else:
                print(f"File not found: {path}")
        
        # Load sounds
        for emote, path in audio_files.items():
            if os.path.exists(path):
                try:
                    self.emote_sounds[emote] = path
                    print(f"Loaded sound: {emote}")
                except Exception as e:
                    print(f"Failed to load sound {path}: {e}")
            else:
                print(f"Sound not found: {path}")
    
    def play_sound(self, emote):
        """Play sound for emote with cooldown"""
        current_time = time.time()
        if current_time - self.last_sound_time > self.sound_cooldown:
            # Try direct emote name first, then check mapping
            sound_emote = emote
            if emote not in self.emote_sounds:
                sound_emote = self.emote_map.get(emote, emote)
            
            if sound_emote in self.emote_sounds:
                try:
                    sound_path = self.emote_sounds[sound_emote]
                    pygame.mixer.music.load(sound_path)
                    pygame.mixer.music.play()
                    self.last_sound_time = current_time
                    print(f"Playing sound: {sound_emote} - {sound_path}")
                except Exception as e:
                    print(f"Error playing sound {sound_emote}: {e}")
    
    def overlay_image(self, background, overlay, x, y):
        """Overlay image with alpha channel support"""
        h, w = overlay.shape[:2]
        
        # Ensure we don't go out of bounds
        if y + h > background.shape[0]:
            h = background.shape[0] - y
            overlay = overlay[:h, :]
        if x + w > background.shape[1]:
            w = background.shape[1] - x
            overlay = overlay[:, :w]
        
        if overlay.shape[2] == 4:  # Has alpha channel
            overlay_rgb = overlay[:, :, :3]
            alpha = overlay[:, :, 3] / 255.0
            
            for c in range(3):
                background[y:y+h, x:x+w, c] = (
                    alpha * overlay_rgb[:, :, c] +
                    (1 - alpha) * background[y:y+h, x:x+w, c]
                )
        else:
            background[y:y+h, x:x+w] = overlay
        
        return background
    
    def calculate_distance(self, p1, p2):
        """Calculate Euclidean distance between two points"""
        return np.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2 + (p1.z - p2.z)**2)
    
    def detect_smile(self, landmarks):
        """Detect if person is smiling"""
        left_mouth = landmarks[61]
        right_mouth = landmarks[291]
        top_lip = landmarks[13]
        bottom_lip = landmarks[14]
        
        mouth_width = self.calculate_distance(left_mouth, right_mouth)
        mouth_height = self.calculate_distance(top_lip, bottom_lip)
        
        ratio = mouth_width / (mouth_height + 0.001)
        return ratio > 3.0, ratio
    
    def detect_mouth_open(self, landmarks):
        """Detect if mouth is wide open"""
        top_lip = landmarks[13]
        bottom_lip = landmarks[14]
        mouth_height = self.calculate_distance(top_lip, bottom_lip)
        return mouth_height > 0.04
    
    def detect_yawn(self, landmarks):
        """Detect yawning (mouth very wide open)"""
        top_lip = landmarks[13]
        bottom_lip = landmarks[14]
        left_mouth = landmarks[61]
        right_mouth = landmarks[291]
        
        mouth_height = self.calculate_distance(top_lip, bottom_lip)
        mouth_width = self.calculate_distance(left_mouth, right_mouth)
        
        # Yawn has high height and relatively normal width
        return mouth_height > 0.06 and mouth_width / mouth_height < 1.5
    
    def detect_eyebrows_furrowed(self, landmarks):
        """Detect furrowed eyebrows (angry)"""
        left_inner = landmarks[55]
        right_inner = landmarks[285]
        distance = self.calculate_distance(left_inner, right_inner)
        return distance < 0.1
    
    def detect_eyes_squinting(self, landmarks):
        """Detect squinting eyes"""
        left_top = landmarks[159]
        left_bottom = landmarks[145]
        left_height = abs(left_top.y - left_bottom.y)
        
        right_top = landmarks[386]
        right_bottom = landmarks[374]
        right_height = abs(right_top.y - right_bottom.y)
        
        avg_height = (left_height + right_height) / 2
        return avg_height < 0.015
    
    def detect_thumbs_up(self, hand_landmarks):
        """Detect thumbs up gesture"""
        thumb_tip = hand_landmarks.landmark[4]
        thumb_ip = hand_landmarks.landmark[3]
        index_tip = hand_landmarks.landmark[8]
        pinky_tip = hand_landmarks.landmark[20]
        
        thumb_up = thumb_tip.y < thumb_ip.y
        fingers_closed = index_tip.y > thumb_ip.y and pinky_tip.y > thumb_ip.y
        
        return thumb_up and fingers_closed
    
    def detect_thumbs_down(self, hand_landmarks):
        """Detect thumbs down gesture"""
        thumb_tip = hand_landmarks.landmark[4]
        thumb_ip = hand_landmarks.landmark[3]
        index_tip = hand_landmarks.landmark[8]
        pinky_tip = hand_landmarks.landmark[20]
        
        thumb_down = thumb_tip.y > thumb_ip.y
        fingers_closed = index_tip.y < thumb_ip.y and pinky_tip.y < thumb_ip.y
        
        return thumb_down and fingers_closed
    
    def detect_emote(self, face_landmarks, hand_results):
        """Main emote detection logic"""
        emote = "Neutral"
        
        # Face expression detection
        if face_landmarks:
            landmarks = face_landmarks.landmark
            
            is_smiling, smile_ratio = self.detect_smile(landmarks)
            mouth_open = self.detect_mouth_open(landmarks)
            yawn = self.detect_yawn(landmarks)
            eyebrows_furrowed = self.detect_eyebrows_furrowed(landmarks)
            eyes_squinting = self.detect_eyes_squinting(landmarks)
            
            # Determine emote based on combination of features
            if yawn:
                emote = "Yawn"
            elif eyes_squinting and is_smiling and mouth_open:
                emote = "King Laugh"
            elif is_smiling and mouth_open:
                emote = "Laughing"
            elif is_smiling:
                emote = "Happy"
            elif eyebrows_furrowed:
                emote = "Angry"
            elif mouth_open and not is_smiling:
                emote = "Crying"
        
        # Hand gesture detection (overrides face expressions)
        if hand_results.multi_hand_landmarks:
            for hand_landmarks in hand_results.multi_hand_landmarks:
                if self.detect_thumbs_up(hand_landmarks):
                    emote = "Thumbs Up"
                    break
                elif self.detect_thumbs_down(hand_landmarks):
                    emote = "Thumbs Down"
                    break
        
        return emote
    
    def run(self):
        """Main application loop"""
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        print("\n" + "="*50)
        print("Clash Royale Emote Detector Started!")
        print("="*50)
        print("Controls:")
        print("  - Smile = Happy/Laugh")
        print("  - Open mouth WIDE = Yawn")
        print("  - Furrowed brows = Angry")
        print("  - Open mouth (sad) = Crying")
        print("  - Thumbs Up/Down = Thumbs")
        print("  - Press 'q' to quit")
        print("="*50 + "\n")
        
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("Failed to capture frame")
                continue
            
            # Flip frame horizontally for selfie view
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process frame with MediaPipe
            face_results = self.face_mesh.process(rgb_frame)
            hand_results = self.hands.process(rgb_frame)
            
            # Draw hand landmarks
            if hand_results.multi_hand_landmarks:
                for hand_landmarks in hand_results.multi_hand_landmarks:
                    self.mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        self.mp_hands.HAND_CONNECTIONS,
                        self.mp_drawing_styles.get_default_hand_landmarks_style(),
                        self.mp_drawing_styles.get_default_hand_connections_style()
                    )
            
            # Detect emote
            face_landmarks = None
            if face_results.multi_face_landmarks:
                face_landmarks = face_results.multi_face_landmarks[0]
            
            new_emote = self.detect_emote(face_landmarks, hand_results)
            
            # Update emote with smoothing
            if new_emote != self.current_emote:
                self.emote_history.append(new_emote)
                if len(self.emote_history) >= 3 and self.emote_history.count(new_emote) >= 2:
                    self.current_emote = new_emote
                    self.emote_time = time.time()
                    
                    # Play sound if emote changed
                    if self.current_emote != self.last_emote:
                        self.play_sound(self.current_emote)
                        self.last_emote = self.current_emote
            
            # Display emote image or GIF
            display_emote = self.emote_map.get(self.current_emote, self.current_emote)
            
            # Check if it's a GIF
            if display_emote in self.emote_gifs:
                # Update GIF frame
                current_time = time.time()
                if current_time - self.gif_last_update > self.gif_frame_delay:
                    self.gif_frame_index = (self.gif_frame_index + 1) % len(self.emote_gifs[display_emote])
                    self.gif_last_update = current_time
                
                # Get current frame
                img = self.emote_gifs[display_emote][self.gif_frame_index]
                x = frame.shape[1] - img.shape[1] - 20
                y = 20
                frame = self.overlay_image(frame, img, x, y)
            
            # Check if it's a static image
            elif display_emote in self.emote_images:
                img = self.emote_images[display_emote]
                x = frame.shape[1] - img.shape[1] - 20
                y = 20
                frame = self.overlay_image(frame, img, x, y)
            
            # Draw emote name
            cv2.putText(frame, f"EMOTE: {self.current_emote}", (20, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            cv2.putText(frame, f"EMOTE: {self.current_emote}", (20, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
            
            # Show frame
            cv2.imshow('Clash Royale Emote Detector', frame)
            
            if cv2.waitKey(5) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        pygame.mixer.quit()

if __name__ == "__main__":
    detector = ClashRoyaleEmoteDetector()
    detector.run()
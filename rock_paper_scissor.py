import cv2
import mediapipe as mp
import random
import time
from flask import Flask, render_template_string, Response
import numpy as np

app = Flask(__name__)

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Game state
game_state = {
    'player_choice': None,
    'computer_choice': None,
    'result': None,
    'countdown': 0,
    'game_active': False,
    'player_score': 0,
    'computer_score': 0,
    'result_display_time': 0,
    'show_restart_prompt': False
}

def calculate_distance(point1, point2):
    """Calculate Euclidean distance between two points"""
    return np.sqrt((point1.x - point2.x)**2 + (point1.y - point2.y)**2 + (point1.z - point2.z)**2)

def detect_hand_gesture(hand_landmarks):
    """Detect Rock, Paper, or Scissors gesture with improved accuracy"""
    if not hand_landmarks:
        return None
    
    landmarks = hand_landmarks.landmark
    
    # Key landmarks
    wrist = landmarks[0]
    
    # Finger tips
    thumb_tip = landmarks[4]
    index_tip = landmarks[8]
    middle_tip = landmarks[12]
    ring_tip = landmarks[16]
    pinky_tip = landmarks[20]
    
    # Finger PIP joints (middle joints)
    thumb_ip = landmarks[3]
    index_pip = landmarks[6]
    middle_pip = landmarks[10]
    ring_pip = landmarks[14]
    pinky_pip = landmarks[18]
    
    # Finger MCP joints (knuckles)
    index_mcp = landmarks[5]
    middle_mcp = landmarks[9]
    ring_mcp = landmarks[13]
    pinky_mcp = landmarks[17]
    
    # Check if each finger is extended (tip is higher than PIP joint)
    index_extended = index_tip.y < index_pip.y
    middle_extended = middle_tip.y < middle_pip.y
    ring_extended = ring_tip.y < ring_pip.y
    pinky_extended = pinky_tip.y < pinky_pip.y
    
    # More strict check: tip should also be higher than MCP
    index_fully_extended = index_tip.y < index_mcp.y
    middle_fully_extended = middle_tip.y < middle_mcp.y
    ring_fully_extended = ring_tip.y < ring_mcp.y
    pinky_fully_extended = pinky_tip.y < pinky_mcp.y
    
    # Check if fingers are curled (tip is lower than PIP joint)
    index_curled = index_tip.y > index_pip.y
    middle_curled = middle_tip.y > middle_pip.y
    ring_curled = ring_tip.y > ring_pip.y
    pinky_curled = pinky_tip.y > pinky_pip.y
    
    # Calculate distances from palm
    palm_base = landmarks[0]  # Wrist
    
    index_distance = calculate_distance(index_tip, palm_base)
    middle_distance = calculate_distance(middle_tip, palm_base)
    ring_distance = calculate_distance(ring_tip, palm_base)
    pinky_distance = calculate_distance(pinky_tip, palm_base)
    
    # SCISSORS: Index and Middle extended, Ring and Pinky curled
    if (index_extended and middle_extended and ring_curled and pinky_curled):
        # Additional verification
        if (index_distance > 0.25 and middle_distance > 0.25 and 
            ring_distance < 0.22 and pinky_distance < 0.20):
            return "Scissors"
    
    # ROCK: All fingers curled
    if (index_curled and middle_curled and ring_curled and pinky_curled):
        # All fingers should be close to palm
        if (index_distance < 0.22 and middle_distance < 0.22 and 
            ring_distance < 0.20 and pinky_distance < 0.18):
            return "Rock"
    
    # PAPER: All fingers extended
    if (index_fully_extended and middle_fully_extended and 
        ring_fully_extended and pinky_fully_extended):
        # All fingers should be far from palm
        if (index_distance > 0.28 and middle_distance > 0.30 and 
            ring_distance > 0.26 and pinky_distance > 0.24):
            return "Paper"
    
    return None

def detect_thumbs_up(hand_landmarks):
    """Detect thumbs up gesture with improved accuracy"""
    if not hand_landmarks:
        return False
    
    landmarks = hand_landmarks.landmark
    
    # Key points
    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]
    thumb_mcp = landmarks[2]
    
    index_tip = landmarks[8]
    index_pip = landmarks[6]
    middle_tip = landmarks[12]
    middle_pip = landmarks[10]
    ring_tip = landmarks[16]
    ring_pip = landmarks[14]
    pinky_tip = landmarks[20]
    pinky_pip = landmarks[18]
    
    wrist = landmarks[0]
    palm_center = landmarks[9]
    
    # Thumb should be pointing up (tip above all thumb joints)
    thumb_pointing_up = (thumb_tip.y < thumb_ip.y and 
                        thumb_ip.y < thumb_mcp.y and
                        thumb_tip.y < wrist.y)
    
    # All other fingers should be curled (tips below their PIP joints)
    index_curled = index_tip.y > index_pip.y
    middle_curled = middle_tip.y > middle_pip.y
    ring_curled = ring_tip.y > ring_pip.y
    pinky_curled = pinky_tip.y > pinky_pip.y
    
    is_thumbs_up = (thumb_pointing_up and index_curled and middle_curled and 
                    ring_curled and pinky_curled)
    
    return is_thumbs_up

def determine_winner(player, computer):
    """Determine the winner of the game"""
    if player == computer:
        return "Tie!"
    elif (player == "Rock" and computer == "Scissors") or \
         (player == "Paper" and computer == "Rock") or \
         (player == "Scissors" and computer == "Paper"):
        return "You Win!"
    else:
        return "Computer Wins!"

def generate_frames():
    """Generate video frames with hand detection and game overlay"""
    camera = cv2.VideoCapture(0)
    start_time = 0
    countdown_started = False
    gesture_buffer = []  # Buffer to stabilize gesture detection
    buffer_size = 5
    
    while True:
        success, frame = camera.read()
        if not success:
            break
        
        # Flip frame horizontally for mirror view
        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape
        
        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)
        
        # Create a black background for hand-only view
        hand_frame = np.zeros((h, w, 3), dtype=np.uint8)
        
        current_gesture = None
        is_thumbs_up = False
        
        # Draw hand landmarks on black background
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw hand skeleton with enhanced visibility
                mp_drawing.draw_landmarks(
                    hand_frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=3, circle_radius=5),
                    mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=3)
                )
                
                # Highlight finger tips for debugging
                landmarks = hand_landmarks.landmark
                finger_tips = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky
                colors = [(255, 0, 255), (255, 255, 0), (0, 255, 255), (255, 128, 0), (128, 0, 255)]
                
                for tip_id, color in zip(finger_tips, colors):
                    tip = landmarks[tip_id]
                    x, y = int(tip.x * w), int(tip.y * h)
                    cv2.circle(hand_frame, (x, y), 8, color, -1)
                
                # Detect gestures
                current_gesture = detect_hand_gesture(hand_landmarks)
                is_thumbs_up = detect_thumbs_up(hand_landmarks)
                
                # Show finger status for debugging
                index_ext = landmarks[8].y < landmarks[6].y
                middle_ext = landmarks[12].y < landmarks[10].y
                ring_ext = landmarks[16].y < landmarks[14].y
                pinky_ext = landmarks[20].y < landmarks[18].y
                
                finger_status = f"I:{1 if index_ext else 0} M:{1 if middle_ext else 0} R:{1 if ring_ext else 0} P:{1 if pinky_ext else 0}"
                cv2.putText(hand_frame, finger_status, (10, h - 60),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)
                
                # Add to gesture buffer for stability
                if current_gesture:
                    gesture_buffer.append(current_gesture)
                    if len(gesture_buffer) > buffer_size:
                        gesture_buffer.pop(0)
                else:
                    gesture_buffer.clear()
                
                # Get most common gesture from buffer
                if len(gesture_buffer) >= 3:
                    stable_gesture = max(set(gesture_buffer), key=gesture_buffer.count)
                    current_gesture = stable_gesture
                
                # Display current gesture with color coding
                gesture_color = (0, 255, 255)  # Yellow default
                if current_gesture == "Rock":
                    gesture_color = (255, 100, 100)  # Blue-ish
                elif current_gesture == "Paper":
                    gesture_color = (100, 255, 100)  # Green-ish
                elif current_gesture == "Scissors":
                    gesture_color = (100, 100, 255)  # Red-ish
                
                # Only show gesture detection when not showing results
                if not game_state['result']:
                    if is_thumbs_up:
                        cv2.putText(hand_frame, "👍 Thumbs Up!", (10, 50),
                                  cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                    elif current_gesture:
                        cv2.putText(hand_frame, f"Gesture: {current_gesture}", (10, 50),
                                  cv2.FONT_HERSHEY_SIMPLEX, 1, gesture_color, 3)
                    else:
                        cv2.putText(hand_frame, "No clear gesture detected", (10, 50),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 100), 2)
                
                # Game logic
                if not countdown_started and not game_state['result']:
                    cv2.putText(hand_frame, "Show THUMBS UP to start!", (w//2 - 250, h//2),
                              cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    cv2.putText(hand_frame, "👍", (w//2 - 30, h//2 + 60),
                              cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 3)
                    
                    if is_thumbs_up:
                        countdown_started = True
                        start_time = time.time()
                        game_state['game_active'] = True
                        game_state['result'] = None
                        game_state['show_restart_prompt'] = False
                        gesture_buffer.clear()
                
                elif countdown_started and game_state['game_active']:
                    elapsed = time.time() - start_time
                    countdown = 3 - int(elapsed)
                    
                    if countdown > 0:
                        cv2.putText(hand_frame, f"Ready: {countdown}", (w//2 - 100, h//2),
                                  cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 165, 255), 3)
                        cv2.putText(hand_frame, "Prepare your gesture!", (w//2 - 180, h//2 + 60),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                    elif countdown == 0:
                        cv2.putText(hand_frame, "SHOOT!", (w//2 - 100, h//2),
                                  cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
                        cv2.putText(hand_frame, "Hold your gesture NOW!", (w//2 - 200, h//2 + 60),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                    else:
                        # Capture player choice after shoot
                        if game_state['player_choice'] is None and current_gesture and elapsed > 3.8:
                            game_state['player_choice'] = current_gesture
                            game_state['computer_choice'] = random.choice(["Rock", "Paper", "Scissors"])
                            result = determine_winner(game_state['player_choice'], game_state['computer_choice'])
                            game_state['result'] = result
                            game_state['result_display_time'] = time.time()  # Record when result was shown
                            
                            # Update scores
                            if "You Win" in result:
                                game_state['player_score'] += 1
                            elif "Computer Wins" in result:
                                game_state['computer_score'] += 1
                            
                            game_state['game_active'] = False
                            gesture_buffer.clear()
        
        # Display game results
        if game_state['result']:
            # Calculate time since result was displayed
            time_since_result = time.time() - game_state['result_display_time']
            
            # Show result for 3 seconds, then show restart prompt
            if time_since_result >= 3:
                game_state['show_restart_prompt'] = True
            
            # Result box background
            cv2.rectangle(hand_frame, (w//2 - 300, h//2 - 150), (w//2 + 300, h//2 + 250), (40, 40, 40), -1)
            cv2.rectangle(hand_frame, (w//2 - 300, h//2 - 150), (w//2 + 300, h//2 + 250), (255, 255, 255), 2)
            
            cv2.putText(hand_frame, f"You: {game_state['player_choice']}", (w//2 - 250, h//2 - 80),
                      cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 2)
            cv2.putText(hand_frame, f"Computer: {game_state['computer_choice']}", (w//2 - 250, h//2 - 30),
                      cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 2)
            
            # Display result with different colors
            result_color = (0, 255, 255)  # Yellow for tie
            if "You Win" in game_state['result']:
                result_color = (0, 255, 0)  # Green for win
            elif "Computer Wins" in game_state['result']:
                result_color = (0, 0, 255)  # Red for loss
            
            cv2.putText(hand_frame, game_state['result'], (w//2 - 150, h//2 + 50),
                      cv2.FONT_HERSHEY_SIMPLEX, 1.8, result_color, 3)
            
            # Show restart prompt after 3 seconds
            if game_state['show_restart_prompt']:
                cv2.putText(hand_frame, "Show THUMBS UP to play again", (w//2 - 280, h//2 + 150),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(hand_frame, "👍", (w//2 - 30, h//2 + 200),
                          cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 3)
                
                # Reset for next round when thumbs up is detected
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        if detect_thumbs_up(hand_landmarks):
                            game_state['player_choice'] = None
                            game_state['computer_choice'] = None
                            game_state['result'] = None
                            game_state['show_restart_prompt'] = False
                            countdown_started = False
                            gesture_buffer.clear()
            else:
                # Show countdown timer during first 3 seconds
                remaining_time = 3 - int(time_since_result)
                cv2.putText(hand_frame, f"Next round in {remaining_time}...", (w//2 - 180, h//2 + 150),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
        
        # Display scores with background
        cv2.rectangle(hand_frame, (5, h - 50), (w - 5, h - 5), (40, 40, 40), -1)
        cv2.putText(hand_frame, f"Score - You: {game_state['player_score']} | Computer: {game_state['computer_score']}", 
                   (15, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Instructions banner
        cv2.rectangle(hand_frame, (0, 0), (w, 80), (40, 40, 40), -1)
        cv2.putText(hand_frame, "Rock = ALL FINGERS DOWN | Paper = ALL FINGERS UP | Scissors = ONLY 2 UP", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
        
        # Encode frame
        ret, buffer = cv2.imencode('.jpg', hand_frame)
        frame = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    
    camera.release()

@app.route('/')
def index():
    """Render the main page"""
    return render_template_string('''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Rock Paper Scissors - Hand Gesture Game</title>
        <style>
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                margin: 0;
                padding: 0;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                display: flex;
                flex-direction: column;
                align-items: center;
                min-height: 100vh;
            }
            h1 {
                color: white;
                margin: 20px 0;
                text-shadow: 2px 2px 4px rgba(0,0,0,0.5);
                font-size: 2.5em;
            }
            .container {
                background: white;
                border-radius: 15px;
                padding: 20px;
                box-shadow: 0 10px 30px rgba(0,0,0,0.3);
                max-width: 900px;
                margin-bottom: 20px;
            }
            .video-container {
                border: 5px solid #667eea;
                border-radius: 10px;
                overflow: hidden;
                margin: 20px 0;
                box-shadow: 0 5px 15px rgba(0,0,0,0.2);
            }
            img {
                width: 100%;
                height: auto;
                display: block;
            }
            .instructions {
                background: #f8f9fa;
                padding: 20px;
                border-radius: 10px;
                margin: 20px 0;
            }
            .instructions h2 {
                margin-top: 0;
                color: #667eea;
            }
            .instructions ul {
                margin: 10px 0;
                padding-left: 20px;
            }
            .instructions li {
                margin: 10px 0;
                line-height: 1.6;
            }
            .emoji {
                font-size: 60px;
                margin: 10px;
            }
            .gesture-guide {
                display: flex;
                justify-content: space-around;
                margin: 20px 0;
                flex-wrap: wrap;
            }
            .gesture-item {
                text-align: center;
                margin: 15px;
                padding: 20px;
                background: white;
                border-radius: 10px;
                box-shadow: 0 3px 10px rgba(0,0,0,0.1);
                transition: transform 0.2s;
                min-width: 150px;
            }
            .gesture-item:hover {
                transform: translateY(-5px);
                box-shadow: 0 5px 20px rgba(0,0,0,0.2);
            }
            .highlight {
                background: linear-gradient(135deg, #fff3cd 0%, #ffe69c 100%);
                padding: 15px;
                border-radius: 8px;
                border-left: 5px solid #ffc107;
                margin: 15px 0;
                font-weight: bold;
            }
            .tip-box {
                background: #d1ecf1;
                border-left: 5px solid #17a2b8;
                padding: 15px;
                border-radius: 8px;
                margin: 15px 0;
            }
            .tip-box h3 {
                margin-top: 0;
                color: #0c5460;
            }
            .warning-box {
                background: #f8d7da;
                border-left: 5px solid #dc3545;
                padding: 15px;
                border-radius: 8px;
                margin: 15px 0;
            }
            .warning-box h3 {
                margin-top: 0;
                color: #721c24;
            }
            .finger-indicator {
                font-size: 14px;
                color: #666;
                margin-top: 5px;
            }
            .new-feature {
                background: #d4edda;
                border-left: 5px solid #28a745;
                padding: 15px;
                border-radius: 8px;
                margin: 15px 0;
            }
            .new-feature h3 {
                margin-top: 0;
                color: #155724;
            }
        </style>
    </head>
    <body>
        <h1>🎮 Rock Paper Scissors - Hand Gesture Game ✋</h1>
        <div class="container">
            <div class="video-container">
                <img src="{{ url_for('video_feed') }}" alt="Game Feed">
            </div>
            
            <div class="instructions">
                <h2>📋 How to Play:</h2>
                <div class="highlight">
                    👍 Show THUMBS UP to start/restart the game!
                </div>
                
                <div class="new-feature">
                    <h3>🆕 New Feature: Timed Result Display</h3>
                    <ul>
                        <li>Results are displayed for <strong>3 seconds</strong></li>
                        <li>After 3 seconds, you'll see the restart prompt</li>
                        <li>Results stay visible while you prepare to restart</li>
                    </ul>
                </div>
                
                <ul>
                    <li>Show <strong>THUMBS UP</strong> to begin</li>
                    <li>Wait for the countdown (3, 2, 1, SHOOT!)</li>
                    <li>Make your gesture RIGHT AFTER "SHOOT!" appears</li>
                    <li><strong>HOLD your gesture steady</strong> for 1-2 seconds</li>
                    <li>Results will display for <strong>3 seconds</strong></li>
                    <li>After countdown, <strong>show THUMBS UP</strong> to play again</li>
                </ul>
                
                <div class="gesture-guide">
                    <div class="gesture-item">
                        <div class="emoji">👍</div>
                        <strong>Thumbs Up</strong><br>
                        <small>Start/Restart</small>
                        <div class="finger-indicator">Only thumb up</div>
                    </div>
                    <div class="gesture-item">
                        <div class="emoji">✊</div>
                        <strong>Rock</strong><br>
                        <small>ALL Fingers DOWN</small>
                        <div class="finger-indicator">Tight fist</div>
                    </div>
                    <div class="gesture-item">
                        <div class="emoji">✋</div>
                        <strong>Paper</strong><br>
                        <small>ALL Fingers UP</small>
                        <div class="finger-indicator">Flat & spread</div>
                    </div>
                    <div class="gesture-item">
                        <div class="emoji">✌️</div>
                        <strong>Scissors</strong><br>
                        <small>ONLY 2 Fingers UP</small>
                        <div class="finger-indicator">Index + Middle ONLY</div>
                    </div>
                </div>
                
                <div class="warning-box">
                    <h3>⚠️ FOR SCISSORS - Very Important!</h3>
                    <ul>
                        <li><strong>ONLY Index and Middle fingers should point UP</strong></li>
                        <li><strong>Ring and Pinky MUST be completely CURLED DOWN</strong></li>
                        <li>Make sure your two fingers are STRAIGHT and pointing upward</li>
                        <li>Keep the other fingers TIGHTLY curled into your palm</li>
                        <li>Look at the finger status indicator (I:1 M:1 R:0 P:0 = Scissors)</li>
                    </ul>
                </div>
                
                <div class="tip-box">
                    <h3>💡 Tips for Better Detection:</h3>
                    <ul>
                        <li><strong>Rock:</strong> Close ALL fingers into a TIGHT fist - no fingers sticking out</li>
                        <li><strong>Paper:</strong> Spread ALL 5 fingers wide with palm FLAT toward camera</li>
                        <li><strong>Scissors:</strong> Index + Middle UP and STRAIGHT, Ring + Pinky DOWN and CURLED</li>
                        <li><strong>Thumbs Up:</strong> Only thumb pointing straight up, curl other 4 fingers</li>
                        <li>Keep your hand well-lit and in center of frame</li>
                        <li>Hold gesture steady - don't move your hand</li>
                        <li>Watch the colored dots on fingertips for feedback</li>
                        <li>Check bottom-left corner: I=Index, M=Middle, R=Ring, P=Pinky (1=up, 0=down)</li>
                    </ul>
                </div>
            </div>
        </div>
    </body>
    </html>
    ''')

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    return Response(generate_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    print("🎮 Starting Rock Paper Scissors Game...")
    print("📱 Open your browser and go to: http://localhost:5000")
    print("✋ Make sure your webcam is connected!")
    print("👍 Show THUMBS UP to start playing!")
    print("\n🆕 New Feature: Results display for 3 seconds before restart prompt")
    print("\n💡 Gesture Tips:")
    print("   - Rock: ALL fingers completely closed in fist")
    print("   - Paper: ALL fingers extended and spread wide")
    print("   - Scissors: ONLY index and middle UP, ring and pinky DOWN")
    print("\n🔍 Watch the finger status indicator at bottom left:")
    print("   I:1 M:1 R:0 P:0 = Scissors ✌️")
    print("   I:0 M:0 R:0 P:0 = Rock ✊")
    print("   I:1 M:1 R:1 P:1 = Paper ✋")
    app.run(debug=True, threaded=True)
from flask import Flask, render_template, request, jsonify, send_file
import replicate
import os
from werkzeug.utils import secure_filename
import traceback

# Initialize Google TTS Client
tts_client = None
try:
    from google.cloud import texttospeech
    tts_client = texttospeech.TextToSpeechClient()
    print("✓ Google TTS client initialized successfully")
except ImportError:
    print("⚠ Warning: google-cloud-texttospeech not installed. TTS feature will be disabled.")
except Exception as e:
    print(f"⚠ Warning: Could not initialize TTS client: {e}")

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'uploads'
AUDIO_FOLDER = 'static/audio'
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['AUDIO_FOLDER'] = AUDIO_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size

# Create necessary folders
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(AUDIO_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return render_template('index.html')

def generate_tts_audio(transcript, filename):
    """Converts transcript text to speech and saves it as an MP3 file."""
    if not tts_client:
        return None, "TTS client not initialized. Install google-cloud-texttospeech and set up credentials."

    try:
        synthesis_input = texttospeech.SynthesisInput(text=transcript)

        voice = texttospeech.VoiceSelectionParams(
            language_code="en-US", 
            ssml_gender=texttospeech.SsmlVoiceGender.NEUTRAL
        )

        audio_config = texttospeech.AudioConfig(
            audio_encoding=texttospeech.AudioEncoding.MP3
        )

        response = tts_client.synthesize_speech(
            input=synthesis_input, voice=voice, audio_config=audio_config
        )

        audio_filepath = os.path.join(app.config['AUDIO_FOLDER'], f"{filename}.mp3")
        with open(audio_filepath, "wb") as out:
            out.write(response.audio_content)
        
        print(f"✓ Audio generated: {audio_filepath}")
        return audio_filepath, None
    except Exception as e:
        print(f"✗ TTS Error: {str(e)}")
        return None, str(e)


@app.route('/process', methods=['POST'])
def process_video():
    print("\n=== Starting video processing ===")
    
    if 'video' not in request.files:
        print("✗ No video file in request")
        return jsonify({'error': 'No video file provided'}), 400
    
    file = request.files['video']
    
    if file.filename == '':
        print("✗ Empty filename")
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        print(f"✗ Invalid file type: {file.filename}")
        return jsonify({'error': 'Invalid file type. Please upload MP4, AVI, MOV, or MKV'}), 400
    
    unique_id = os.urandom(8).hex()
    filepath = ""
    audio_filepath = ""

    try:
        # 1. Save uploaded file
        original_filename = secure_filename(file.filename)
        filename = f"{unique_id}_{original_filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        print(f"✓ File saved: {filepath}")
        
        # 2. Process with Replicate (Lip Reading)
        print("→ Sending to Replicate API...")
        with open(filepath, "rb") as video_file:
            output = replicate.run(
                "basord/lip-reading-ai-vsr:ef752b7211e3dbca200e82a8e5d00373e0a8c52d6974b61f9dfcb92f698fefe4",
                input={"video": video_file}
            )
        print(f"✓ Replicate response received: {output}")
        
        # 3. Extract Transcript
        if isinstance(output, dict):
            transcript = output.get('transcript', 'No transcript found.')
        elif isinstance(output, str):
            import json
            try:
                parsed = json.loads(output)
                transcript = parsed.get('transcript', output)
            except:
                transcript = output
        else:
            transcript = str(output)
        
        print(f"✓ Transcript extracted: {transcript}")

        # 4. Generate Text-to-Speech Audio
        audio_url = None
        tts_error = None
        
        if tts_client:
            print("→ Generating TTS audio...")
            audio_filepath, error = generate_tts_audio(transcript, unique_id)
            if error:
                tts_error = error
                print(f"⚠ TTS failed: {error}")
            else:
                audio_url = f"/static/audio/{unique_id}.mp3"
                print(f"✓ Audio URL: {audio_url}")
        else:
            tts_error = "TTS not available (client not initialized)"
            print("⚠ TTS skipped: client not initialized")
        
        # 5. Clean up uploaded file
        os.remove(filepath)
        print("✓ Video file cleaned up")
        
        # 6. Return response
        response_data = {
            'success': True, 
            'output': transcript,
            'audio_url': audio_url
        }
        
        if tts_error:
            response_data['tts_error'] = tts_error
        
        print("✓ Sending response to client")
        return jsonify(response_data)
    
    except Exception as e:
        print(f"\n✗ ERROR OCCURRED:")
        print(traceback.format_exc())
        
        # Clean up files if they exist
        if filepath and os.path.exists(filepath):
            os.remove(filepath)
            print("✓ Cleaned up video file after error")
        if audio_filepath and os.path.exists(audio_filepath):
            os.remove(audio_filepath)
            print("✓ Cleaned up audio file after error")
        
        error_message = f'Processing failed: {str(e)}'
        print(f"✗ Returning error: {error_message}")
        return jsonify({'error': error_message}), 500


@app.route('/generate-tts', methods=['POST'])
def generate_tts():
    """Manual TTS generation endpoint"""
    print("\n=== Manual TTS Generation ===")
    
    try:
        data = request.get_json()
        text = data.get('text', '')
        
        if not text:
            print("✗ No text provided")
            return jsonify({'error': 'No text provided'}), 400
        
        print(f"→ Generating audio for: {text[:50]}...")
        
        unique_id = os.urandom(8).hex()
        audio_filepath, error = generate_tts_audio(text, unique_id)
        
        if error:
            print(f"✗ TTS Error: {error}")
            return jsonify({'error': error}), 500
        
        audio_url = f"/static/audio/{unique_id}.mp3"
        print(f"✓ Audio generated: {audio_url}")
        
        return jsonify({
            'success': True,
            'audio_url': audio_url
        })
    
    except Exception as e:
        print(f"✗ TTS Generation Error: {str(e)}")
        print(traceback.format_exc())
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("\n" + "="*50)
    print("🚀 Starting Lip Reading AI Server")
    print("="*50)
    
    # Check for Replicate API token
    if not os.environ.get('REPLICATE_API_TOKEN'):
        print("⚠ WARNING: REPLICATE_API_TOKEN not found in environment!")
        print("   Set it with: export REPLICATE_API_TOKEN='your_token'")
    else:
        print("✓ Replicate API token found")
    
    # Clean old audio files
    try:
        for f in os.listdir(app.config['AUDIO_FOLDER']):
            os.remove(os.path.join(app.config['AUDIO_FOLDER'], f))
        print("✓ Cleaned up old audio files")
    except:
        pass
    
    print("\n🌐 Server running at: http://localhost:5000")
    print("="*50 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
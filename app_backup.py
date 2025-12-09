
# ===============================================================================
# FIXED EMOTION MUSIC SYSTEM - PROPER AUDIO FILE HANDLING
# Fixes SpeechBrain audio loading issues
# ===============================================================================

import numpy as np
import streamlit as st
import cv2
import pandas as pd
from collections import Counter
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
import librosa
import torch
import torchaudio
import tempfile
import os
import pyaudio
import wave
import warnings
warnings.filterwarnings('ignore')

# ------------------- DATA LOADING -------------------
@st.cache_data
def load_music_data():
    """Load and preprocess music dataset"""
    try:
        df = pd.read_csv(r"C:\Users\HP\Desktop\Projects\Emotion-based-music-recommendation-system\muse_v3.csv")

        df['link'] = df['lastfm_url']
        df['name'] = df['track']
        df['emotional'] = df['number_of_emotion_tags']
        df['pleasant'] = df['valence_tags']

        df = df[['name', 'emotional', 'pleasant', 'link', 'artist']]
        df = df.sort_values(by=["emotional", "pleasant"])
        df = df.reset_index(drop=True)

        # Split dataset into emotion groups
        df_sad = df[:18000]
        df_fear = df[18000:36000]
        df_angry = df[36000:54000]
        df_neutral = df[54000:72000]
        df_happy = df[72000:]

        return df_sad, df_fear, df_angry, df_neutral, df_happy
    except Exception as e:
        st.error(f"Error loading music data: {e}")
        # Create dummy data for testing
        dummy_data = pd.DataFrame({
            'name': [f'Sample Song {i}' for i in range(100)],
            'artist': [f'Artist {i}' for i in range(100)],
            'link': ['https://www.last.fm'] * 100,
            'emotional': [1] * 100,
            'pleasant': [1] * 100
        })
        return dummy_data[:20], dummy_data[20:40], dummy_data[40:60], dummy_data[60:80], dummy_data[80:100]

# Load music data
df_sad, df_fear, df_angry, df_neutral, df_happy = load_music_data()

# ------------------- FIXED VOICE EMOTION RECOGNITION -------------------

class FixedVoiceEmotionRecognizer:
    def __init__(self):
        self.model = None
        self.model_type = None

    def load_speechbrain_model(self):
        """Load SpeechBrain model with proper error handling"""
        try:
            from speechbrain.inference.interfaces import foreign_class

            st.info("🔄 Loading SpeechBrain model...")

            # Load the model
            classifier = foreign_class(
                source="speechbrain/emotion-recognition-wav2vec2-IEMOCAP", 
                pymodule_file="custom_interface.py", 
                classname="CustomEncoderWav2vec2Classifier",
                savedir="tmpdir_speechbrain"  # Use a specific directory
            )

            st.success("✅ SpeechBrain model loaded!")
            return classifier, "speechbrain"

        except Exception as e:
            st.warning(f"SpeechBrain failed: {str(e)[:150]}...")
            return None, None

    def load_alternative_model(self):
        """Load alternative working model"""
        try:
            from transformers import pipeline

            st.info("🔄 Loading alternative model...")

            # Use a different model that works better
            classifier = pipeline(
                "audio-classification",
                model="superb/wav2vec2-base-superb-er",
                device=-1  # Use CPU
            )

            st.success("✅ Alternative model loaded!")
            return classifier, "pipeline"

        except Exception as e:
            st.warning(f"Alternative failed: {str(e)[:100]}...")
            return None, None

    def load_model(self):
        """Load best available model"""
        # Try SpeechBrain first
        model, model_type = self.load_speechbrain_model()
        if model is not None:
            self.model = model
            self.model_type = model_type
            return True

        # Try alternative
        model, model_type = self.load_alternative_model()
        if model is not None:
            self.model = model
            self.model_type = model_type
            return True

        # Fallback to offline
        st.info("🔄 Using offline feature analysis...")
        self.model_type = "offline"
        return True

    def predict_with_speechbrain(self, audio_file):
        """Predict with SpeechBrain - FIXED VERSION"""
        try:
            # Ensure the file path is properly formatted
            if not os.path.exists(audio_file):
                st.error(f"Audio file not found: {audio_file}")
                return None

            # Check file size
            file_size = os.path.getsize(audio_file)
            if file_size == 0:
                st.error("Audio file is empty")
                return None

            st.info(f"📁 Processing file: {os.path.basename(audio_file)} ({file_size} bytes)")

            # Try to load with librosa first to validate the file
            try:
                y_test, sr_test = librosa.load(audio_file, sr=None)
                st.info(f"✅ Audio validation: {len(y_test)} samples at {sr_test}Hz")

                if len(y_test) == 0:
                    st.error("Audio file contains no data")
                    return None

            except Exception as e:
                st.error(f"Audio validation failed: {e}")
                return None

            # Now use SpeechBrain
            try:
                out_prob, score, index, text_lab = self.model.classify_file(audio_file)

                # Handle the results
                if isinstance(text_lab, list):
                    emotion = text_lab[0] if len(text_lab) > 0 else "unknown"
                else:
                    emotion = str(text_lab)

                if hasattr(score, '__getitem__') and len(score) > 0:
                    confidence = float(score[0])
                else:
                    confidence = float(score) if score is not None else 0.0

                st.success(f"🎯 SpeechBrain detected: {emotion} (confidence: {confidence:.3f})")

                # Map IEMOCAP emotions to our standard set
                emotion_mapping = {
                    'neu': 'neutral', 'hap': 'happy', 'ang': 'angry', 
                    'sad': 'sad', 'exc': 'excited', 'fru': 'frustrated'
                }

                mapped_emotion = emotion_mapping.get(emotion, emotion)

                # Return multiple emotions for better fusion
                emotions = [mapped_emotion]

                # Add secondary emotions based on confidence
                if confidence > 0.7:
                    if mapped_emotion == 'excited':
                        emotions.append('happy')
                    elif mapped_emotion == 'frustrated':
                        emotions.append('angry')

                # Always include neutral as a fallback
                if 'neutral' not in emotions:
                    emotions.append('neutral')

                return emotions[:3]

            except Exception as e:
                st.error(f"SpeechBrain classify_file failed: {e}")
                return None

        except Exception as e:
            st.error(f"SpeechBrain prediction error: {e}")
            return None

    def predict_with_pipeline(self, audio_file):
        """Predict using Hugging Face pipeline"""
        try:
            # Validate file first
            if not os.path.exists(audio_file):
                st.error("Audio file not found for pipeline")
                return None

            st.info("🔍 Using Hugging Face pipeline...")
            result = self.model(audio_file)

            emotions = []
            for item in result[:3]:
                emotion = item['label'].lower().replace('_', ' ')
                confidence = item['score']
                emotions.append(emotion)
                st.success(f"🎯 Pipeline: {emotion} ({confidence:.3f})")

            return emotions

        except Exception as e:
            st.error(f"Pipeline prediction failed: {e}")
            return None

    def extract_enhanced_features(self, audio_file):
        """Extract comprehensive audio features"""
        try:
            # Load audio with librosa
            y, sr = librosa.load(audio_file, duration=5, sr=16000)

            if len(y) == 0:
                st.error("No audio data found")
                return None

            st.info(f"📊 Analyzing {len(y)} audio samples...")

            features = {}

            # Basic energy and tempo
            rms = librosa.feature.rms(y=y)[0]
            features['energy'] = np.mean(rms)
            features['energy_std'] = np.std(rms)

            # Tempo analysis
            tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
            features['tempo'] = tempo

            # Spectral features
            spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
            features['spectral_centroid_mean'] = np.mean(spectral_centroids)
            features['spectral_centroid_std'] = np.std(spectral_centroids)

            spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
            features['spectral_rolloff'] = np.mean(spectral_rolloff)

            # Zero crossing rate
            zcr = librosa.feature.zero_crossing_rate(y)[0]
            features['zcr_mean'] = np.mean(zcr)
            features['zcr_std'] = np.std(zcr)

            # MFCC features
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            features['mfcc_mean'] = np.mean(mfccs[0])  # First MFCC coefficient
            features['mfcc_std'] = np.std(mfccs[0])

            # Pitch estimation
            pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
            pitch_values = pitches[pitches > 0]
            if len(pitch_values) > 0:
                features['pitch_mean'] = np.mean(pitch_values)
                features['pitch_std'] = np.std(pitch_values)
            else:
                features['pitch_mean'] = 0
                features['pitch_std'] = 0

            return features

        except Exception as e:
            st.error(f"Enhanced feature extraction failed: {e}")
            return None

    def predict_with_enhanced_features(self, features):
        """Advanced rule-based emotion prediction"""
        if not features:
            return ['neutral']

        emotions = []
        scores = {}

        # Extract features safely
        energy = features.get('energy', 0)
        energy_std = features.get('energy_std', 0)
        tempo = features.get('tempo', 120)
        spectral_centroid_mean = features.get('spectral_centroid_mean', 0)
        spectral_centroid_std = features.get('spectral_centroid_std', 0)
        zcr_mean = features.get('zcr_mean', 0)
        zcr_std = features.get('zcr_std', 0)
        pitch_mean = features.get('pitch_mean', 0)
        pitch_std = features.get('pitch_std', 0)
        mfcc_mean = features.get('mfcc_mean', 0)

        # Enhanced emotion scoring rules

        # Happy: High energy, upbeat tempo, higher pitch, stable features
        scores['happy'] = 0
        if energy > 0.025: scores['happy'] += 0.25
        if tempo > 105: scores['happy'] += 0.25
        if pitch_mean > 140: scores['happy'] += 0.2
        if spectral_centroid_mean > 1400: scores['happy'] += 0.15
        if mfcc_mean > -12: scores['happy'] += 0.15

        # Sad: Low energy, slow tempo, lower pitch, low spectral activity
        scores['sad'] = 0
        if energy < 0.015: scores['sad'] += 0.3
        if tempo < 85: scores['sad'] += 0.3
        if pitch_mean < 120: scores['sad'] += 0.2
        if spectral_centroid_mean < 1000: scores['sad'] += 0.1
        if mfcc_mean < -18: scores['sad'] += 0.1

        # Angry: High energy, variable tempo, high spectral activity
        scores['angry'] = 0
        if energy > 0.035: scores['angry'] += 0.25
        if tempo > 125: scores['angry'] += 0.2
        if spectral_centroid_std > 400: scores['angry'] += 0.25
        if zcr_mean > 0.08: scores['angry'] += 0.15
        if energy_std > 0.01: scores['angry'] += 0.15

        # Fearful: Variable features, high uncertainty, moderate energy
        scores['fearful'] = 0
        if zcr_std > 0.015: scores['fearful'] += 0.3
        if spectral_centroid_std > 350: scores['fearful'] += 0.2
        if 0.015 < energy < 0.035: scores['fearful'] += 0.2
        if pitch_std > 25: scores['fearful'] += 0.15
        if energy_std > 0.008: scores['fearful'] += 0.15

        # Excited: High energy, fast tempo, high pitch variation
        scores['excited'] = 0
        if energy > 0.04: scores['excited'] += 0.3
        if tempo > 135: scores['excited'] += 0.3
        if pitch_std > 35: scores['excited'] += 0.2
        if spectral_centroid_mean > 1600: scores['excited'] += 0.2

        # Neutral: Moderate, balanced features
        scores['neutral'] = 0.15  # Base score
        if 0.015 < energy < 0.03: scores['neutral'] += 0.25
        if 80 < tempo < 120: scores['neutral'] += 0.25
        if 100 < pitch_mean < 160: scores['neutral'] += 0.15
        if 1000 < spectral_centroid_mean < 1500: scores['neutral'] += 0.15
        if -18 < mfcc_mean < -8: scores['neutral'] += 0.2

        # Sort by confidence
        sorted_emotions = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        # Select emotions with reasonable confidence
        for emotion, score in sorted_emotions:
            if score > 0.25 and len(emotions) < 3:
                emotions.append(emotion)

        # Ensure we have at least one emotion
        if not emotions:
            emotions = ['neutral']

        # Display detailed analysis
        st.info("🎯 Enhanced Feature Analysis Results:")
        for emotion, score in sorted_emotions[:5]:
            st.text(f"   {emotion.title()}: {score:.3f}")

        st.info("📊 Key Audio Features:")
        st.text(f"   Energy: {energy:.4f} (±{energy_std:.4f})")
        st.text(f"   Tempo: {tempo:.1f} BPM")
        st.text(f"   Pitch: {pitch_mean:.1f} Hz (±{pitch_std:.1f})")
        st.text(f"   Spectral Centroid: {spectral_centroid_mean:.1f} Hz (±{spectral_centroid_std:.1f})")
        st.text(f"   Zero Crossing Rate: {zcr_mean:.4f} (±{zcr_std:.4f})")

        return emotions

    def predict_emotion(self, audio_file):
        """Main prediction method with fallback chain"""
        if not self.model_type:
            self.load_model()

        # Try SpeechBrain first
        if self.model_type == "speechbrain":
            result = self.predict_with_speechbrain(audio_file)
            if result:
                return result
            else:
                st.info("🔄 SpeechBrain failed, trying alternative...")

        # Try pipeline approach
        if self.model_type == "pipeline":
            result = self.predict_with_pipeline(audio_file)
            if result:
                return result
            else:
                st.info("🔄 Pipeline failed, using feature analysis...")

        # Use enhanced feature analysis as final fallback
        st.info("🔍 Using enhanced feature-based analysis...")
        features = self.extract_enhanced_features(audio_file)
        return self.predict_with_enhanced_features(features)

def record_audio_fixed(duration=5, sample_rate=16000):
    """Record audio with better file handling"""
    try:
        chunk = 1024
        format = pyaudio.paInt16
        channels = 1

        p = pyaudio.PyAudio()

        # Try to open stream
        try:
            stream = p.open(
                format=format, channels=channels, rate=sample_rate,
                input=True, frames_per_buffer=chunk
            )
        except Exception as e:
            st.error(f"❌ Microphone access failed: {e}")
            p.terminate()
            return None

        frames = []
        st.info(f"🎤 Recording for {duration} seconds...")

        progress = st.progress(0)
        total_frames = int(sample_rate / chunk * duration)

        for i in range(total_frames):
            try:
                data = stream.read(chunk, exception_on_overflow=False)
                frames.append(data)
                progress.progress((i + 1) / total_frames)
            except Exception as e:
                st.warning(f"Recording interruption: {e}")
                break

        progress.empty()
        stream.stop_stream()
        stream.close()
        p.terminate()

        if not frames:
            st.error("❌ No audio data captured")
            return None

        # Create a proper temporary file with .wav extension
        # Use delete=False so we can access it after closing
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.wav', prefix='emotion_')
        temp_path = temp_file.name
        temp_file.close()  # Close the file handle so we can write to it

        try:
            # Write the audio data
            wf = wave.open(temp_path, 'wb')
            wf.setnchannels(channels)
            wf.setsampwidth(p.get_sample_size(format))
            wf.setframerate(sample_rate)
            wf.writeframes(b''.join(frames))
            wf.close()

            # Verify the file was created and has content
            if os.path.exists(temp_path):
                file_size = os.path.getsize(temp_path)
                if file_size > 0:
                    st.success(f"✅ Audio recorded! File: {os.path.basename(temp_path)} ({file_size} bytes)")
                    return temp_path
                else:
                    st.error("❌ Audio file is empty")
                    os.unlink(temp_path)
                    return None
            else:
                st.error("❌ Audio file was not created")
                return None

        except Exception as e:
            st.error(f"❌ Error saving audio: {e}")
            try:
                os.unlink(temp_path)
            except:
                pass
            return None

    except Exception as e:
        st.error(f"❌ Recording failed: {e}")
        return None

# ------------------- EMOTION PROCESSING (unchanged) -------------------

def combine_emotions(facial_emotions, voice_emotions, facial_weight=0.6, voice_weight=0.4):
    """Combine emotions with weights"""

    emotion_mapping = {
        'Angry': 'angry', 'Disgusted': 'disgust', 'Fearful': 'fearful',
        'Happy': 'happy', 'Neutral': 'neutral', 'Sad': 'sad', 
        'Surprised': 'surprised', 'excited': 'happy', 'frustrated': 'angry'
    }

    # Map emotions
    mapped_facial = [emotion_mapping.get(e, e.lower()) for e in facial_emotions]
    mapped_voice = [emotion_mapping.get(e, e.lower()) for e in voice_emotions]

    # Count and weight
    facial_counts = Counter(mapped_facial)
    voice_counts = Counter(mapped_voice)

    combined_scores = {}
    all_emotions = set(list(facial_counts.keys()) + list(voice_counts.keys()))

    for emotion in all_emotions:
        facial_score = facial_counts.get(emotion, 0) * facial_weight
        voice_score = voice_counts.get(emotion, 0) * voice_weight
        combined_scores[emotion] = facial_score + voice_score

    # Return top emotions
    sorted_emotions = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
    final_emotions = [emotion for emotion, score in sorted_emotions if score > 0][:3]

    return final_emotions if final_emotions else ['neutral']

def preprocess_emotions(raw_list):
    """Remove duplicates preserving order"""
    if not raw_list:
        return []

    seen = set()
    result = []
    for emotion in raw_list:
        if emotion not in seen:
            seen.add(emotion)
            result.append(emotion)

    return result

def recommend_songs(emotions):
    """Generate recommendations"""
    if not emotions:
        return pd.DataFrame()

    data = pd.DataFrame()

    emotion_df_mapping = {
        'neutral': df_neutral, 'angry': df_angry, 'fearful': df_fear,
        'happy': df_happy, 'sad': df_sad, 'disgust': df_angry, 
        'surprised': df_happy, 'excited': df_happy
    }

    try:
        for i, emotion in enumerate(emotions[:3]):
            sample_size = [25, 15, 10][i] if i < 3 else 10
            target_df = emotion_df_mapping.get(emotion.lower(), df_neutral)

            if target_df is not None and len(target_df) > 0:
                sample_data = target_df.sample(n=min(sample_size, len(target_df)))
                data = pd.concat([data, sample_data], ignore_index=True)

    except Exception as e:
        st.error(f"Song selection error: {e}")
        return df_neutral.sample(n=20) if df_neutral is not None else pd.DataFrame()

    return data.reset_index(drop=True)

# ------------------- FACIAL MODEL (unchanged) -------------------

@st.cache_resource
def load_facial_model():
    """Load facial emotion model"""
    try:
        model = Sequential()
        model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(48, 48, 1)))
        model.add(Conv2D(64, kernel_size=(3, 3), activation='relu'))
        model.add(MaxPooling2D(pool_size=(2, 2)))
        model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
        model.add(MaxPooling2D(pool_size=(2, 2)))
        model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
        model.add(MaxPooling2D(pool_size=(2, 2)))
        model.add(Dropout(0.25))
        model.add(Flatten())
        model.add(Dense(1024, activation='relu'))
        model.add(Dropout(0.5))
        model.add(Dense(7, activation='softmax'))

        model.load_weights(r'C:\Users\HP\Desktop\Projects\Emotion-based-music-recommendation-system\model.h5')
        return model
    except Exception as e:
        st.error(f"Facial model error: {e}")
        return None

face_model = load_facial_model()
face_emotion_dict = {
    0: "Angry", 1: "Disgusted", 2: "Fearful", 
    3: "Happy", 4: "Neutral", 5: "Sad", 6: "Surprised"
}

cv2.ocl.setUseOpenCL(False)

# ------------------- STREAMLIT APP -------------------

st.set_page_config(
    page_title="AI Music Mood Matcher", 
    page_icon="🎵",
    layout="wide"
)

# Styling
st.markdown("""
<style>
    .main-header {
        text-align: center;
        color: #1f77b4;
        font-size: 2.5rem;
        font-weight: bold;
        margin-bottom: 1rem;
    }
    .emotion-card {
        background: linear-gradient(45deg, #f0f2f6, #e8eaf6);
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem;
        text-align: center;
        border-left: 4px solid #1f77b4;
    }
    .stButton > button {
        width: 100%;
        border-radius: 25px;
        height: 3rem;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">🎵 AI Music Mood Matcher</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; color: #666; font-size: 1.2rem;">AI-powered music recommendations based on your emotions</p>', unsafe_allow_html=True)

# Session state
if 'facial_emotions' not in st.session_state:
    st.session_state.facial_emotions = []
if 'voice_emotions' not in st.session_state:
    st.session_state.voice_emotions = []
if 'voice_recognizer' not in st.session_state:
    st.session_state.voice_recognizer = FixedVoiceEmotionRecognizer()

# Tabs
tab1, tab2, tab3 = st.tabs(["🎭 Facial Analysis", "🎤 Voice Analysis", "🎵 Music Recommendations"])

# ------------------- FACIAL TAB (unchanged but with fixed display) -------------------
with tab1:
    st.markdown("### 🎭 Facial Emotion Detection")

    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        if st.button('📹 Start Facial Analysis', type="primary"):
            if face_model is None:
                st.error("❌ Facial model not available")
            else:
                with st.spinner("Opening camera..."):
                    cap = cv2.VideoCapture(0)

                    if not cap.isOpened():
                        st.error("❌ Camera not accessible")
                    else:
                        st.success("✅ Camera ready! Press 's' to stop")

                        detected_emotions = []
                        count = 0

                        try:
                            while True:
                                ret, frame = cap.read()
                                if not ret:
                                    break

                                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                                face_cascade = cv2.CascadeClassifier(
                                    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                                )
                                faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

                                for (x, y, w, h) in faces:
                                    roi_gray = gray[y:y + h, x:x + w]
                                    cropped_img = np.expand_dims(
                                        np.expand_dims(cv2.resize(roi_gray, (48, 48)), -1), 0
                                    )
                                    prediction = face_model.predict(cropped_img, verbose=0)
                                    max_index = int(np.argmax(prediction))
                                    confidence = float(np.max(prediction))

                                    emotion = face_emotion_dict[max_index]
                                    detected_emotions.append(emotion)

                                    cv2.rectangle(frame, (x, y - 50), (x + w, y + h + 10), (0, 255, 0), 3)
                                    cv2.putText(frame, f"{emotion} ({confidence:.2f})", (x + 5, y - 20),
                                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

                                cv2.imshow('Facial Detection - Press S to Stop', 
                                          cv2.resize(frame, (800, 600), interpolation=cv2.INTER_CUBIC))

                                count += 1
                                if cv2.waitKey(1) & 0xFF == ord('s'):
                                    break
                                if count >= 100:
                                    break

                        except Exception as e:
                            st.error(f"Detection error: {e}")
                        finally:
                            cap.release()
                            cv2.destroyAllWindows()

                        if detected_emotions:
                            st.session_state.facial_emotions = preprocess_emotions(detected_emotions)
                            st.success(f"✅ Detected: {st.session_state.facial_emotions}")
                        else:
                            st.warning("⚠️ No faces detected")

    # Display emotions safely
    if st.session_state.facial_emotions:
        st.markdown("#### Current Facial Emotions:")

        num_emotions = len(st.session_state.facial_emotions)
        max_cols = min(num_emotions, 4)

        if max_cols > 0:
            cols = st.columns(max_cols)
            for i in range(max_cols):
                if i < len(st.session_state.facial_emotions):
                    emotion = st.session_state.facial_emotions[i]
                    with cols[i]:
                        st.markdown(f'<div class="emotion-card">😊 {emotion}</div>', unsafe_allow_html=True)

# ------------------- FIXED VOICE TAB -------------------
with tab2:
    st.markdown("### 🎤 Voice Emotion Analysis")
    st.markdown("*Speak naturally and clearly for best results*")

    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        duration = st.slider("Recording Duration (seconds)", 3, 10, 5)

        if st.button('🎙️ Analyze Voice Emotion', type="primary"):
            # Record audio with fixed handling
            audio_file = record_audio_fixed(duration=duration)

            if audio_file:
                with st.spinner("🔍 Analyzing voice emotions..."):
                    try:
                        emotions = st.session_state.voice_recognizer.predict_emotion(audio_file)

                        if emotions:
                            st.session_state.voice_emotions = preprocess_emotions(emotions)
                            st.success(f"✅ Voice emotions detected: {st.session_state.voice_emotions}")
                            st.balloons()  # Celebrate success!
                        else:
                            st.error("❌ Voice analysis failed")

                    except Exception as e:
                        st.error(f"❌ Analysis error: {e}")

                    finally:
                        # Always clean up the temporary file
                        try:
                            if os.path.exists(audio_file):
                                os.unlink(audio_file)
                                st.info("🧹 Temporary file cleaned up")
                        except Exception as cleanup_error:
                            st.warning(f"Cleanup warning: {cleanup_error}")
            else:
                st.error("❌ Recording failed. Please check microphone permissions.")

    # Display voice emotions safely
    if st.session_state.voice_emotions:
        st.markdown("#### Current Voice Emotions:")

        num_emotions = len(st.session_state.voice_emotions)
        max_cols = min(num_emotions, 4)

        if max_cols > 0:
            cols = st.columns(max_cols)
            for i in range(max_cols):
                if i < len(st.session_state.voice_emotions):
                    emotion = st.session_state.voice_emotions[i]
                    with cols[i]:
                        st.markdown(f'<div class="emotion-card">🎤 {emotion}</div>', unsafe_allow_html=True)

# ------------------- MUSIC TAB (unchanged) -------------------
with tab3:
    st.markdown("### 🎵 Music Recommendations")

    # Status
    col1, col2 = st.columns(2)

    with col1:
        facial_count = len(st.session_state.facial_emotions)
        facial_latest = st.session_state.facial_emotions[0] if facial_count > 0 else "None"
        st.metric("Facial Emotions", facial_count, facial_latest)

    with col2:
        voice_count = len(st.session_state.voice_emotions)
        voice_latest = st.session_state.voice_emotions[0] if voice_count > 0 else "None"
        st.metric("Voice Emotions", voice_count, voice_latest)

    # Settings
    with st.expander("⚙️ Fusion Settings"):
        col1, col2 = st.columns(2)
        with col1:
            facial_weight = st.slider("Facial Weight", 0.0, 1.0, 0.6, 0.1)
        with col2:
            voice_weight = st.slider("Voice Weight", 0.0, 1.0, 0.4, 0.1)

        # Normalize
        total = facial_weight + voice_weight
        if total > 0:
            facial_weight /= total
            voice_weight /= total

    # Generate recommendations
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button('🎵 Get Music Recommendations', type="primary"):
            if not st.session_state.facial_emotions and not st.session_state.voice_emotions:
                st.warning("⚠️ Please analyze emotions first!")
            else:
                with st.spinner("🎼 Finding songs..."):
                    final_emotions = combine_emotions(
                        st.session_state.facial_emotions,
                        st.session_state.voice_emotions,
                        facial_weight, voice_weight
                    )

                    st.success(f"🎯 **Mood Profile**: {', '.join(final_emotions)}")

                    # Get songs
                    songs = recommend_songs(final_emotions)

                    if len(songs) == 0:
                        st.error("❌ No songs found")
                    else:
                        st.markdown("---")
                        st.markdown("### 🎼 Your Personalized Playlist")
                        st.markdown(f"*Curated for: {', '.join(final_emotions)}*")

                        for idx, row in songs.iterrows():
                            col1, col2 = st.columns([1, 5])

                            with col1:
                                st.markdown(f"**#{idx + 1}**")

                            with col2:
                                st.markdown(f"**[{row['name']}]({row['link']})**")
                                st.markdown(f"*by {row['artist']}*")

                            if idx < 24:
                                st.markdown("---")
                            else:
                                break

# ------------------- SIDEBAR -------------------
with st.sidebar:
    st.header("🎮 Control Center")

    # Status
    st.subheader("📊 Current Status")

    if st.session_state.facial_emotions:
        st.success(f"🎭 {len(st.session_state.facial_emotions)} facial emotions")
        for emotion in st.session_state.facial_emotions[:3]:
            st.text(f"   • {emotion}")
    else:
        st.info("🎭 No facial emotions")

    if st.session_state.voice_emotions:
        st.success(f"🎤 {len(st.session_state.voice_emotions)} voice emotions")
        for emotion in st.session_state.voice_emotions[:3]:
            st.text(f"   • {emotion}")
    else:
        st.info("🎤 No voice emotions")

    st.markdown("---")

    # Controls
    st.subheader("🔄 Actions")

    if st.button("Clear Facial", type="secondary"):
        st.session_state.facial_emotions = []
        st.success("Cleared!")
        st.experimental_rerun()

    if st.button("Clear Voice", type="secondary"):
        st.session_state.voice_emotions = []
        st.success("Cleared!")
        st.experimental_rerun()

    if st.button("Clear All", type="secondary"):
        st.session_state.facial_emotions = []
        st.session_state.voice_emotions = []
        st.success("All cleared!")
        st.experimental_rerun()

    # Help
    st.markdown("---")
    st.subheader("📖 Guide")
    st.markdown("""
    **🎭 Facial:** Camera → Natural expression → Press 's'

    **🎤 Voice:** Record → Speak clearly → Wait for analysis

    **🎵 Music:** Run analyses → Get recommendations
    """)

# Footer
st.markdown("---")
st.markdown(
    '<p style="text-align: center; color: #666;">🎵 Powered by AI • Enhanced Audio Processing • Real-time Emotion Detection</p>',
    unsafe_allow_html=True
)

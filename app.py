# ===============================================================================
# EMOTION MUSIC SYSTEM - ENHANCED WITH DEMPSTER-SHAFER FUSION
# Beautiful UI + Fixed Audio Processing
# ===============================================================================

import numpy as np
import streamlit as st
import cv2
import pandas as pd
from collections import Counter
from itertools import combinations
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

# ===============================================================================
# DEMPSTER-SHAFER FUSION CLASS
# ===============================================================================

class DempsterShaferFusion:
    """
    Dempster-Shafer Evidence Theory for Multimodal Emotion Fusion
    Handles uncertainty and conflict between facial and voice models
    """
    
    def __init__(self):
        self.emotions = ['happy', 'sad', 'angry', 'neutral', 'fear', 'disgust', 'surprised']
    
    def fuse_emotions(self, facial_emotion, facial_conf, voice_emotion, voice_conf):
        """
        Combine facial and voice emotions using Dempster-Shafer Theory
        """
        # Create mass functions (belief distributions)
        facial_mass = {
            frozenset([facial_emotion]): facial_conf,
            frozenset(self.emotions): 1 - facial_conf
        }
        
        voice_mass = {
            frozenset([voice_emotion]): voice_conf,
            frozenset(self.emotions): 1 - voice_conf
        }
        
        # Dempster's combination rule
        combined = {}
        conflict = 0.0
        
        for focal1, mass1 in facial_mass.items():
            for focal2, mass2 in voice_mass.items():
                intersection = focal1 & focal2
                
                if intersection:
                    combined[intersection] = combined.get(intersection, 0) + (mass1 * mass2)
                else:
                    conflict += mass1 * mass2
        
        # Normalize
        if conflict < 1.0:
            K = 1 - conflict
            combined = {k: v/K for k, v in combined.items()}
        
        # Extract final emotion
        final_beliefs = {}
        for focal_set, mass_val in combined.items():
            if len(focal_set) == 1:
                emotion = list(focal_set)[0]
                final_beliefs[emotion] = mass_val
        
        if final_beliefs:
            final_emotion = max(final_beliefs, key=final_beliefs.get)
            confidence = final_beliefs[final_emotion]
            return final_emotion, confidence, conflict
        else:
            return facial_emotion, facial_conf, 0.0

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
        
        df_sad = df[:18000]
        df_fear = df[18000:36000]
        df_angry = df[36000:54000]
        df_neutral = df[54000:72000]
        df_happy = df[72000:]
        
        return df_sad, df_fear, df_angry, df_neutral, df_happy
    except Exception as e:
        st.error(f"Error loading music data: {e}")
        dummy_data = pd.DataFrame({
            'name': [f'Sample Song {i}' for i in range(100)],
            'artist': [f'Artist {i}' for i in range(100)],
            'link': ['https://www.last.fm'] * 100,
            'emotional': [1] * 100,
            'pleasant': [1] * 100
        })
        return dummy_data[:20], dummy_data[20:40], dummy_data[40:60], dummy_data[60:80], dummy_data[80:100]

df_sad, df_fear, df_angry, df_neutral, df_happy = load_music_data()

# ------------------- VOICE EMOTION RECOGNITION -------------------

class FixedVoiceEmotionRecognizer:
    def __init__(self):
        self.model = None
        self.model_type = None

    def load_speechbrain_model(self):
        """Load SpeechBrain model"""
        try:
            from speechbrain.inference.interfaces import foreign_class
            st.info("🔄 Loading SpeechBrain model...")
            
            classifier = foreign_class(
                source="speechbrain/emotion-recognition-wav2vec2-IEMOCAP",
                pymodule_file="custom_interface.py",
                classname="CustomEncoderWav2vec2Classifier",
                savedir="tmpdir_speechbrain"
            )
            st.success("✅ SpeechBrain model loaded!")
            return classifier, "speechbrain"
        except Exception as e:
            st.warning(f"SpeechBrain unavailable")
            return None, None

    def load_alternative_model(self):
        """Load alternative model"""
        try:
            from transformers import pipeline
            st.info("🔄 Loading alternative model...")
            
            classifier = pipeline(
                "audio-classification",
                model="superb/wav2vec2-base-superb-er",
                device=-1
            )
            st.success("✅ Alternative model loaded!")
            return classifier, "pipeline"
        except Exception as e:
            return None, None

    def load_model(self):
        """Load best available model"""
        model, model_type = self.load_speechbrain_model()
        if model is not None:
            self.model = model
            self.model_type = model_type
            return True
        
        model, model_type = self.load_alternative_model()
        if model is not None:
            self.model = model
            self.model_type = model_type
            return True
        
        st.info("🔄 Using offline feature analysis...")
        self.model_type = "offline"
        return True

    def predict_with_speechbrain(self, audio_file):
        """Predict with SpeechBrain"""
        try:
            if not os.path.exists(audio_file):
                return None
            
            file_size = os.path.getsize(audio_file)
            if file_size == 0:
                return None
            
            y_test, sr_test = librosa.load(audio_file, sr=None)
            if len(y_test) == 0:
                return None
            
            out_prob, score, index, text_lab = self.model.classify_file(audio_file)
            
            emotion = text_lab[0] if isinstance(text_lab, list) else str(text_lab)
            confidence = float(score[0]) if hasattr(score, '__getitem__') else float(score)
            
            emotion_mapping = {
                'neu': 'neutral', 'hap': 'happy', 'ang': 'angry',
                'sad': 'sad', 'exc': 'excited', 'fru': 'frustrated'
            }
            
            mapped_emotion = emotion_mapping.get(emotion, emotion)
            emotions = [mapped_emotion]
            
            if confidence > 0.7:
                if mapped_emotion == 'excited':
                    emotions.append('happy')
                elif mapped_emotion == 'frustrated':
                    emotions.append('angry')
            
            st.session_state.voice_confidence = confidence
            return emotions[:3]
        except:
            return None

    def predict_with_pipeline(self, audio_file):
        """Predict using pipeline"""
        try:
            result = self.model(audio_file)
            emotions = []
            confidences = []
            
            for item in result[:3]:
                emotion = item['label'].lower().replace('_', ' ')
                confidence = item['score']
                emotions.append(emotion)
                confidences.append(confidence)
            
            if confidences:
                st.session_state.voice_confidence = max(confidences)
            
            return emotions
        except:
            return None

    def extract_enhanced_features(self, audio_file):
        """Extract audio features - FIXED VERSION"""
        try:
            y, sr = librosa.load(audio_file, duration=5, sr=16000)
            
            if len(y) == 0:
                return None
            
            features = {}
            
            # Basic energy
            rms = librosa.feature.rms(y=y)[0]
            features['energy'] = float(np.mean(rms))
            features['energy_std'] = float(np.std(rms))
            
            # Tempo - FIXED: Extract scalar value
            tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
            features['tempo'] = float(tempo) if isinstance(tempo, np.ndarray) else float(tempo)
            
            # Spectral features
            spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
            features['spectral_centroid_mean'] = float(np.mean(spectral_centroids))
            features['spectral_centroid_std'] = float(np.std(spectral_centroids))
            
            spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
            features['spectral_rolloff'] = float(np.mean(spectral_rolloff))
            
            # Zero crossing rate
            zcr = librosa.feature.zero_crossing_rate(y)[0]
            features['zcr_mean'] = float(np.mean(zcr))
            features['zcr_std'] = float(np.std(zcr))
            
            # MFCC
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            features['mfcc_mean'] = float(np.mean(mfccs[0]))
            features['mfcc_std'] = float(np.std(mfccs[0]))
            
            # Pitch
            pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
            pitch_values = pitches[pitches > 0]
            
            if len(pitch_values) > 0:
                features['pitch_mean'] = float(np.mean(pitch_values))
                features['pitch_std'] = float(np.std(pitch_values))
            else:
                features['pitch_mean'] = 0.0
                features['pitch_std'] = 0.0
            
            return features
        except Exception as e:
            st.error(f"Feature extraction failed: {e}")
            return None

    def predict_with_enhanced_features(self, features):
        """Rule-based emotion prediction"""
        if not features:
            return ['neutral']
        
        scores = {}
        
        energy = features.get('energy', 0)
        tempo = features.get('tempo', 120)
        spectral_centroid_mean = features.get('spectral_centroid_mean', 0)
        pitch_mean = features.get('pitch_mean', 0)
        mfcc_mean = features.get('mfcc_mean', 0)
        
        # Scoring
        scores['happy'] = 0
        if energy > 0.025: scores['happy'] += 0.25
        if tempo > 105: scores['happy'] += 0.25
        if pitch_mean > 140: scores['happy'] += 0.2
        if spectral_centroid_mean > 1400: scores['happy'] += 0.15
        if mfcc_mean > -12: scores['happy'] += 0.15
        
        scores['sad'] = 0
        if energy < 0.015: scores['sad'] += 0.3
        if tempo < 85: scores['sad'] += 0.3
        if pitch_mean < 120: scores['sad'] += 0.2
        if spectral_centroid_mean < 1000: scores['sad'] += 0.1
        
        scores['angry'] = 0
        if energy > 0.035: scores['angry'] += 0.25
        if tempo > 125: scores['angry'] += 0.2
        if features.get('spectral_centroid_std', 0) > 400: scores['angry'] += 0.25
        
        scores['fearful'] = 0
        if features.get('zcr_std', 0) > 0.015: scores['fearful'] += 0.3
        if features.get('spectral_centroid_std', 0) > 350: scores['fearful'] += 0.2
        
        scores['neutral'] = 0.15
        if 0.015 < energy < 0.03: scores['neutral'] += 0.25
        if 80 < tempo < 120: scores['neutral'] += 0.25
        
        sorted_emotions = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        
        emotions = []
        for emotion, score in sorted_emotions:
            if score > 0.25 and len(emotions) < 3:
                emotions.append(emotion)
        
        if not emotions:
            emotions = ['neutral']
        
        st.session_state.voice_confidence = sorted_emotions[0][1] if sorted_emotions else 0.5
        
        # BEAUTIFUL DISPLAY
        with st.container():
            st.markdown("""
            <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                        padding: 20px; border-radius: 10px; margin: 10px 0;">
                <h4 style="color: white; margin: 0;">🎯 Voice Analysis Results</h4>
            </div>
            """, unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**🎭 Detected Emotions:**")
                for emotion, score in sorted_emotions[:3]:
                    st.progress(score, text=f"{emotion.title()}: {score:.1%}")
            
            with col2:
                st.markdown("**📊 Audio Properties:**")
                st.metric("Energy", f"{energy:.4f}", help="Voice intensity")
                st.metric("Tempo", f"{tempo:.0f} BPM", help="Speech rate")
                st.metric("Pitch", f"{pitch_mean:.0f} Hz", help="Voice frequency")
        
        return emotions

    def predict_emotion(self, audio_file):
        """Main prediction method"""
        if not self.model_type:
            self.load_model()
        
        if self.model_type == "speechbrain":
            result = self.predict_with_speechbrain(audio_file)
            if result:
                return result
        
        if self.model_type == "pipeline":
            result = self.predict_with_pipeline(audio_file)
            if result:
                return result
        
        features = self.extract_enhanced_features(audio_file)
        return self.predict_with_enhanced_features(features)


def record_audio_fixed(duration=5, sample_rate=16000):
    """Record audio"""
    try:
        chunk = 1024
        format = pyaudio.paInt16
        channels = 1
        
        p = pyaudio.PyAudio()
        
        try:
            stream = p.open(
                format=format,
                channels=channels,
                rate=sample_rate,
                input=True,
                frames_per_buffer=chunk
            )
        except Exception as e:
            st.error(f"❌ Microphone access failed")
            p.terminate()
            return None
        
        frames = []
        
        progress = st.progress(0, text="🎤 Recording...")
        total_frames = int(sample_rate / chunk * duration)
        
        for i in range(total_frames):
            try:
                data = stream.read(chunk, exception_on_overflow=False)
                frames.append(data)
                progress.progress((i + 1) / total_frames, text=f"🎤 Recording... {int((i+1)/total_frames*100)}%")
            except:
                break
        
        progress.empty()
        stream.stop_stream()
        stream.close()
        p.terminate()
        
        if not frames:
            return None
        
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.wav', prefix='emotion_')
        temp_path = temp_file.name
        temp_file.close()
        
        try:
            wf = wave.open(temp_path, 'wb')
            wf.setnchannels(channels)
            wf.setsampwidth(p.get_sample_size(format))
            wf.setframerate(sample_rate)
            wf.writeframes(b''.join(frames))
            wf.close()
            
            if os.path.exists(temp_path) and os.path.getsize(temp_path) > 0:
                st.success("✅ Audio recorded successfully!")
                return temp_path
            else:
                return None
        except:
            return None
    except:
        return None

# ------------------- EMOTION FUSION -------------------

def combine_emotions_dempster_shafer(facial_emotions, voice_emotions):
    """Dempster-Shafer fusion"""
    ds_fusion = DempsterShaferFusion()
    
    emotion_mapping = {
        'Angry': 'angry', 'Disgusted': 'disgust', 'Fearful': 'fear',
        'Happy': 'happy', 'Neutral': 'neutral', 'Sad': 'sad',
        'Surprised': 'surprised', 'excited': 'happy', 'frustrated': 'angry', 'fearful': 'fear'
    }
    
    if facial_emotions:
        facial_emotion = emotion_mapping.get(facial_emotions[0], facial_emotions[0].lower())
        facial_conf = st.session_state.get('facial_confidence', 0.85)
    else:
        facial_emotion = 'neutral'
        facial_conf = 0.5
    
    if voice_emotions:
        voice_emotion = emotion_mapping.get(voice_emotions[0], voice_emotions[0].lower())
        voice_conf = st.session_state.get('voice_confidence', 0.80)
    else:
        voice_emotion = 'neutral'
        voice_conf = 0.5
    
    final_emotion, confidence, conflict = ds_fusion.fuse_emotions(
        facial_emotion, facial_conf,
        voice_emotion, voice_conf
    )
    
    st.session_state.fusion_method = "Dempster-Shafer"
    st.session_state.final_confidence = confidence
    st.session_state.conflict_level = conflict
    st.session_state.facial_input = facial_emotion
    st.session_state.voice_input = voice_emotion
    st.session_state.facial_conf_display = facial_conf
    st.session_state.voice_conf_display = voice_conf
    
    return [final_emotion]

def preprocess_emotions(raw_list):
    """Remove duplicates"""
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
        'fear': df_fear, 'happy': df_happy, 'sad': df_sad,
        'disgust': df_angry, 'surprised': df_happy, 'excited': df_happy
    }
    
    try:
        for i, emotion in enumerate(emotions[:3]):
            sample_size = [25, 15, 10][i] if i < 3 else 10
            target_df = emotion_df_mapping.get(emotion.lower(), df_neutral)
            
            if target_df is not None and len(target_df) > 0:
                sample_data = target_df.sample(n=min(sample_size, len(target_df)))
                data = pd.concat([data, sample_data], ignore_index=True)
    except:
        return df_neutral.sample(n=20) if df_neutral is not None else pd.DataFrame()
    
    return data.reset_index(drop=True)

# ------------------- FACIAL MODEL -------------------

@st.cache_resource
def load_facial_model():
    """Load facial model"""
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
        st.error(f"Model error: {e}")
        return None

face_model = load_facial_model()

face_emotion_dict = {
    0: "Angry", 1: "Disgusted", 2: "Fearful",
    3: "Happy", 4: "Neutral", 5: "Sad", 6: "Surprised"
}

cv2.ocl.setUseOpenCL(False)

# ===============================================================================
# BEAUTIFUL STREAMLIT APP
# ===============================================================================

st.set_page_config(
    page_title="AI Music Mood Matcher",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Enhanced styling
st.markdown("""
<style>
    /* Main container */
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    
    /* Header */
    .header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 30px;
        border-radius: 15px;
        text-align: center;
        color: white;
        margin-bottom: 30px;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
    }
    
    /* Emotion cards */
    .emotion-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 15px;
        margin: 10px 0;
        color: white;
        text-align: center;
        font-weight: bold;
        font-size: 18px;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
        transition: transform 0.3s;
    }
    
    .emotion-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
    }
    
    /* Song cards */
    .song-card {
        background: white;
        padding: 20px;
        border-radius: 12px;
        margin: 10px 0;
        border-left: 5px solid #667eea;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.05);
        transition: all 0.3s;
    }
    
    .song-card:hover {
        box-shadow: 0 4px 20px rgba(102, 126, 234, 0.3);
        transform: translateX(5px);
    }
    
    /* Fusion metrics */
    .fusion-metric {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 20px;
        border-radius: 12px;
        margin: 10px 0;
        color: white;
        box-shadow: 0 4px 15px rgba(245, 87, 108, 0.3);
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 15px 30px;
        border-radius: 25px;
        font-weight: bold;
        font-size: 16px;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
        transition: all 0.3s;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
    }
    
    /* Progress bars */
    .stProgress > div > div {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Metrics */
    [data-testid="stMetricValue"] {
        font-size: 24px;
        font-weight: bold;
        color: #667eea;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 10px 20px;
        background: white;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.05);
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# Beautiful Header
st.markdown("""
<div class="header">
    <h1 style="margin: 0; font-size: 48px;">🎵 AI Music Mood Matcher</h1>
    <p style="margin: 10px 0 0 0; font-size: 18px; opacity: 0.9;">
        Experience personalized music through advanced emotion recognition
    </p>
</div>
""", unsafe_allow_html=True)

# Session state
if 'facial_emotions' not in st.session_state:
    st.session_state.facial_emotions = []
if 'voice_emotions' not in st.session_state:
    st.session_state.voice_emotions = []
if 'voice_recognizer' not in st.session_state:
    st.session_state.voice_recognizer = FixedVoiceEmotionRecognizer()
if 'facial_confidence' not in st.session_state:
    st.session_state.facial_confidence = 0.85
if 'voice_confidence' not in st.session_state:
    st.session_state.voice_confidence = 0.80

# Tabs
tab1, tab2, tab3 = st.tabs(["🎭 Facial Analysis", "🎤 Voice Analysis", "🎵 Recommendations"])

# ------------------- FACIAL TAB -------------------

with tab1:
    st.markdown("### 🎭 Facial Emotion Detection")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        if st.button('📹 Start Camera Analysis', type="primary"):
            if face_model is None:
                st.error("❌ Model unavailable")
            else:
                with st.spinner("Opening camera..."):
                    cap = cv2.VideoCapture(0)
                    
                    if not cap.isOpened():
                        st.error("❌ Camera not accessible")
                    else:
                        st.success("✅ Camera ready! Press 's' to stop")
                        detected_emotions = []
                        confidences = []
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
                                    confidences.append(confidence)
                                    
                                    cv2.rectangle(frame, (x, y - 50), (x + w, y + h + 10), (102, 126, 234), 4)
                                    cv2.putText(frame, f"{emotion} ({confidence:.2f})", 
                                              (x + 5, y - 20), cv2.FONT_HERSHEY_SIMPLEX, 
                                              0.9, (255, 255, 255), 2)
                                
                                cv2.imshow('AI Emotion Detection - Press S to Stop', 
                                         cv2.resize(frame, (900, 700), interpolation=cv2.INTER_CUBIC))
                                
                                count += 1
                                if cv2.waitKey(1) & 0xFF == ord('s'):
                                    break
                                if count >= 100:
                                    break
                        except:
                            pass
                        finally:
                            cap.release()
                            cv2.destroyAllWindows()
                        
                        if detected_emotions:
                            st.session_state.facial_emotions = preprocess_emotions(detected_emotions)
                            if confidences:
                                st.session_state.facial_confidence = float(np.mean(confidences))
                            st.success(f"✅ Detected: {', '.join(st.session_state.facial_emotions)}")
                        else:
                            st.warning("⚠️ No faces detected")
    
    if st.session_state.facial_emotions:
        st.markdown("#### 🎭 Detected Emotions:")
        cols = st.columns(min(len(st.session_state.facial_emotions), 4))
        for i, emotion in enumerate(st.session_state.facial_emotions[:4]):
            with cols[i]:
                st.markdown(f'<div class="emotion-card">{emotion}</div>', unsafe_allow_html=True)

# ------------------- VOICE TAB -------------------

with tab2:
    st.markdown("### 🎤 Voice Emotion Recognition")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        if st.button('🎙️ Record Voice (5 seconds)', type="primary"):
            audio_path = record_audio_fixed(duration=5)
            
            if audio_path:
                st.audio(audio_path)
                
                with st.spinner("🔍 Analyzing emotions..."):
                    voice_emotions = st.session_state.voice_recognizer.predict_emotion(audio_path)
                    
                    if voice_emotions:
                        st.session_state.voice_emotions = voice_emotions
                        st.success(f"✅ Emotions: {', '.join(voice_emotions)}")
                    else:
                        st.error("❌ Detection failed")
                
                try:
                    os.unlink(audio_path)
                except:
                    pass
    
    if st.session_state.voice_emotions:
        st.markdown("#### 🎤 Voice Emotions:")
        cols = st.columns(min(len(st.session_state.voice_emotions), 4))
        for i, emotion in enumerate(st.session_state.voice_emotions[:4]):
            with cols[i]:
                st.markdown(f'<div class="emotion-card">{emotion.title()}</div>', unsafe_allow_html=True)

# ------------------- RECOMMENDATIONS TAB -------------------

with tab3:
    st.markdown("### 🎵 Music Recommendations")
    
    if st.session_state.facial_emotions or st.session_state.voice_emotions:
        final_emotions = combine_emotions_dempster_shafer(
            st.session_state.facial_emotions,
            st.session_state.voice_emotions
        )
        
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #84fab0 0%, #8fd3f4 100%); 
                    padding: 20px; border-radius: 15px; text-align: center; margin: 20px 0;">
            <h3 style="color: white; margin: 0;">🎭 Final Mood: {', '.join([e.title() for e in final_emotions])}</h3>
        </div>
        """, unsafe_allow_html=True)
        
        if 'conflict_level' in st.session_state:
            st.markdown("---")
            st.markdown("#### 🔬 Dempster-Shafer Fusion Analysis")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Fusion Method", "Dempster-Shafer", 
                         help="Evidence Theory with uncertainty modeling")
            
            with col2:
                conflict = st.session_state.conflict_level
                conflict_pct = conflict * 100
                delta = "⚠️ High" if conflict > 0.3 else "✅ Low"
                st.metric("Conflict Level", f"{conflict_pct:.1f}%", delta=delta)
            
            with col3:
                confidence = st.session_state.get('final_confidence', 0.85)
                st.metric("Confidence", f"{confidence*100:.1f}%")
            
            if conflict > 0.3:
                st.warning("⚠️ **High conflict detected** - Your face and voice show different emotions (possible emotional masking)")
            else:
                st.info("✅ **Emotions aligned** - Facial and vocal expressions match well")
        
        st.markdown("---")
        
        recommended_songs = recommend_songs(final_emotions)
        
        if not recommended_songs.empty:
            st.markdown(f"#### 🎵 Your Personalized Playlist ({len(recommended_songs.head(25))} songs)")
            
            for idx, row in recommended_songs.head(25).iterrows():
                st.markdown(f"""
                <div class="song-card">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <div>
                            <strong style="font-size: 18px; color: #667eea;">🎵 {row['name']}</strong><br>
                            <small style="color: #666;">by {row['artist']}</small>
                        </div>
                        <div style="color: #667eea; font-weight: bold;">#{idx+1}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.warning("⚠️ No songs available")
    else:
        st.info("👆 Start by analyzing your emotions in the Facial or Voice tabs")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; padding: 20px; color: #666;">
    <p style="font-size: 14px;">🎵 Powered by Advanced AI • Dempster-Shafer Evidence Theory • Real-time Processing</p>
    <p style="font-size: 12px; opacity: 0.7;">TensorFlow • SpeechBrain • OpenCV • Librosa</p>
</div>
""", unsafe_allow_html=True)

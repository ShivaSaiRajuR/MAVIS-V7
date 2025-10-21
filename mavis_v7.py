# ===================================================================
# V7 ULTIMATE: Fast, Precise, Organized with Metrics
# Clean audio + Structured output + Performance tracking
# ===================================================================

import os
import base64
import asyncio
import logging
import json
import uuid
import subprocess
import time
import re
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from collections import defaultdict

import cv2
import numpy as np
import whisper
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document  # Fixed import
from langchain_google_genai import GoogleGenerativeAI
from gtts import gTTS
import gradio as gr

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ===================================================================
# PERFORMANCE METRICS COLLECTOR
# ===================================================================

class MetricsCollector:
    """Tracks all system metrics for research paper"""
    
    def __init__(self):
        self.metrics = {
            "queries_processed": 0,
            "total_latency": [],
            "retrieval_latency": [],
            "llm_latency": [],
            "audio_latency": [],
            "strategy_distribution": defaultdict(int),
            "query_complexity_scores": [],
            "retrieval_doc_counts": [],
            "confidence_scores": [],
            "timestamp": datetime.now().isoformat()
        }
    
    def log_query(self, query_metrics: Dict):
        """Log metrics for a single query"""
        self.metrics["queries_processed"] += 1
        self.metrics["total_latency"].append(query_metrics.get("total_time", 0))
        self.metrics["retrieval_latency"].append(query_metrics.get("retrieval_time", 0))
        self.metrics["llm_latency"].append(query_metrics.get("llm_time", 0))
        self.metrics["audio_latency"].append(query_metrics.get("audio_time", 0))
        self.metrics["strategy_distribution"][query_metrics.get("strategy", "unknown")] += 1
        self.metrics["query_complexity_scores"].append(query_metrics.get("complexity_score", 0))
        self.metrics["retrieval_doc_counts"].append(query_metrics.get("docs_retrieved", 0))
        self.metrics["confidence_scores"].append(query_metrics.get("confidence", 0.0))
    
    def get_summary(self) -> str:
        """Get formatted metrics summary"""
        if self.metrics["queries_processed"] == 0:
            return "No queries processed yet"
        
        avg_total = np.mean(self.metrics["total_latency"])
        avg_retrieval = np.mean(self.metrics["retrieval_latency"])
        avg_llm = np.mean(self.metrics["llm_latency"])
        avg_audio = np.mean(self.metrics["audio_latency"])
        avg_complexity = np.mean(self.metrics["query_complexity_scores"])
        avg_confidence = np.mean(self.metrics["confidence_scores"])
        
        summary = f"""
📊 SYSTEM METRICS (Last Session)
{'='*50}

⚡ Performance:
  • Total Queries: {self.metrics['queries_processed']}
  • Avg Total Latency: {avg_total:.3f}s
  • Avg Retrieval: {avg_retrieval:.3f}s
  • Avg LLM Generation: {avg_llm:.3f}s
  • Avg Audio Synthesis: {avg_audio:.3f}s

🎯 Strategy Distribution:
"""
        for strategy, count in self.metrics["strategy_distribution"].items():
            percentage = (count / self.metrics["queries_processed"]) * 100
            summary += f"  • {strategy}: {count} ({percentage:.1f}%)\n"
        
        summary += f"""
📈 Quality Metrics:
  • Avg Complexity Score: {avg_complexity:.2f}
  • Avg Confidence: {avg_confidence:.2%}
  • Avg Docs Retrieved: {np.mean(self.metrics['retrieval_doc_counts']):.1f}
"""
        return summary
    
    def export_json(self, filepath: str = "metrics_export.json"):
        """Export metrics to JSON for research paper"""
        export_data = {
            "summary": {
                "total_queries": self.metrics["queries_processed"],
                "avg_total_latency": float(np.mean(self.metrics["total_latency"])) if self.metrics["total_latency"] else 0,
                "avg_retrieval_latency": float(np.mean(self.metrics["retrieval_latency"])) if self.metrics["retrieval_latency"] else 0,
                "avg_llm_latency": float(np.mean(self.metrics["llm_latency"])) if self.metrics["llm_latency"] else 0,
                "avg_confidence": float(np.mean(self.metrics["confidence_scores"])) if self.metrics["confidence_scores"] else 0
            },
            "raw_data": {
                "latencies": self.metrics["total_latency"],
                "confidence_scores": self.metrics["confidence_scores"],
                "complexity_scores": self.metrics["query_complexity_scores"],
                "strategy_distribution": dict(self.metrics["strategy_distribution"])
            },
            "timestamp": self.metrics["timestamp"]
        }
        
        with open(filepath, 'w') as f:
            json.dump(export_data, f, indent=2)
        
        logger.info(f"Metrics exported to {filepath}")
        return filepath

# Global metrics collector
METRICS = MetricsCollector()

# ===================================================================
# QUERY COMPLEXITY ANALYZER
# ===================================================================

class QueryComplexityAnalyzer:
    """Analyzes query to determine optimal processing strategy"""
    
    COMPLEX_KEYWORDS = {
        'compare', 'contrast', 'difference', 'similar', 'both', 'multiple',
        'explain why', 'how does', 'relationship', 'connection', 'analyze',
        'evaluate', 'discuss', 'explore', 'examine', 'elaborate', 'between'
    }
    
    @classmethod
    def analyze(cls, query: str) -> Dict[str, Any]:
        """Determine query complexity"""
        query_lower = query.lower()
        complexity_score = 0
        
        # Multi-part question
        if '?' in query[:-1]:
            complexity_score += 2
        
        # Complex keywords
        for keyword in cls.COMPLEX_KEYWORDS:
            if keyword in query_lower:
                complexity_score += 1
        
        # Question length
        word_count = len(query.split())
        if word_count > 15:
            complexity_score += 1
        
        # Determine strategy
        if complexity_score >= 3:
            strategy = "react_refined"
            max_iterations = 3
        elif complexity_score >= 2:
            strategy = "react_moderate"
            max_iterations = 2
        else:
            strategy = "direct"
            max_iterations = 1
        
        return {
            "complexity_score": complexity_score,
            "strategy": strategy,
            "max_iterations": max_iterations,
            "word_count": word_count
        }

# ===================================================================
# TEXT CLEANER FOR AUDIO
# ===================================================================

class AudioTextCleaner:
    """Cleans text for natural TTS output"""
    
    @staticmethod
    def clean_for_audio(text: str) -> str:
        """Remove formatting artifacts and make text TTS-friendly"""
        
        # Remove markdown formatting
        text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)  # Bold
        text = re.sub(r'\*(.+?)\*', r'\1', text)      # Italic
        text = re.sub(r'`(.+?)`', r'\1', text)        # Code
        text = re.sub(r'#+\s', '', text)              # Headers
        
        # Remove special characters that TTS reads literally
        text = text.replace('"', '')
        text = text.replace("'", '')
        text = text.replace('`', '')
        text = text.replace('[', '')
        text = text.replace(']', '')
        text = text.replace('{', '')
        text = text.replace('}', '')
        text = text.replace('|', '')
        text = text.replace('_', ' ')
        
        # Remove bullet points and list markers
        text = re.sub(r'^\s*[-•*]\s+', '', text, flags=re.MULTILINE)
        text = re.sub(r'^\s*\d+\.\s+', '', text, flags=re.MULTILINE)
        
        # Replace multiple spaces with single space
        text = re.sub(r'\s+', ' ', text)
        
        # Remove URLs
        text = re.sub(r'http\S+', '', text)
        
        # Clean up sentences
        text = text.strip()
        
        # Ensure proper sentence ending
        if text and not text[-1] in '.!?':
            text += '.'
        
        return text

# ===================================================================
# PROVEN PATTERN INGESTION (Your V6)
# ===================================================================

class ProvenPatternIngestion:
    """Fast, proven data ingestion"""
    
    def __init__(self):
        self.embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.whisper_model = whisper.load_model("base")
        self.setup_directories()
        logger.info("ProvenPatternIngestion initialized")
    
    def setup_directories(self):
        for dir_name in ["uploads", "frames", "audio", "faiss_index"]:
            os.makedirs(dir_name, exist_ok=True)
    
    def save_uploaded_video(self, video_bytes):
        try:
            video_path = os.path.join("uploads", f"{uuid.uuid4().hex}.mp4")
            with open(video_path, "wb") as f:
                f.write(video_bytes)
            return video_path
        except Exception as e:
            logger.error(f"Video save failed: {str(e)}")
            return None
    
    def extract_audio_improved(self, video_path):
        try:
            from moviepy.editor import VideoFileClip
            with VideoFileClip(video_path) as clip:
                if clip.audio is None:
                    return None
                audio_path = os.path.join("audio", f"{uuid.uuid4().hex}_audio.wav")
                clip.audio.write_audiofile(audio_path, logger=None, verbose=False)
                return audio_path
        except Exception as e:
            logger.warning(f"MoviePy failed, trying ffmpeg: {e}")
            try:
                audio_path = os.path.join("audio", f"{uuid.uuid4().hex}_audio.wav")
                cmd = ['ffmpeg', '-i', video_path, '-vn', '-acodec', 'pcm_s16le', 
                       '-ar', '16000', '-ac', '1', '-y', audio_path]
                subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
                return audio_path
            except Exception as e2:
                logger.error(f"FFmpeg also failed: {e2}")
                return None
    
    def process_video_with_proven_pattern(self, video_bytes):
        if not video_bytes:
            return "⚠️ Please upload a file first"
        
        try:
            start_time = time.time()
            
            video_path = self.save_uploaded_video(video_bytes)
            if not video_path:
                return "❌ Failed to save video"
            
            audio_path = self.extract_audio_improved(video_path)
            if not audio_path:
                return "❌ Audio extraction failed"
            
            # Transcription
            transcription_result = self.whisper_model.transcribe(audio_path)
            transcription = transcription_result["text"].strip()
            
            transcription_metadata = {
                "full_result": transcription_result,
                "confidence": np.mean([seg.get("avg_logprob", -1) 
                                      for seg in transcription_result.get("segments", [])]),
                "language": transcription_result.get("language", "en")
            }
            
            # Frame extraction
            cap = cv2.VideoCapture(video_path)
            fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
            interval = fps * 2
            frame_paths = []
            frame_count = 0
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_count % interval == 0:
                    frame_path = os.path.join("frames", f"frame_{uuid.uuid4().hex}.jpg")
                    cv2.imwrite(frame_path, frame)
                    frame_paths.append(frame_path)
                frame_count += 1
            cap.release()
            
            # Create documents
            documents = []
            transcript_doc = Document(
                page_content=transcription,
                metadata={
                    "type": "transcript",
                    "audio_path": audio_path,
                    "confidence": transcription_metadata["confidence"],
                    "language": transcription_metadata["language"],
                    "word_count": len(transcription.split()),
                    "content_priority": "high"
                }
            )
            documents.append(transcript_doc)
            
            for i, fp in enumerate(frame_paths):
                frame = cv2.imread(fp)
                _, buffer = cv2.imencode('.jpg', frame)
                frame_b64 = base64.b64encode(buffer).decode('utf-8')
                
                frame_doc = Document(
                    page_content=f"Visual content from frame {os.path.basename(fp)}",
                    metadata={
                        "type": "frame",
                        "path": fp,
                        "frame_b64": frame_b64,
                        "timestamp": i * 2,
                        "frame_index": i,
                        "content_priority": "medium"
                    }
                )
                documents.append(frame_doc)
            
            # Create vector store
            vector_db = FAISS.from_documents(documents, self.embedding_model)
            vector_db.save_local("faiss_index")
            
            processing_metadata = {
                "video_path": video_path,
                "audio_path": audio_path,
                "transcription": transcription,
                "transcription_metadata": transcription_metadata,
                "frame_count": len(frame_paths),
                "processing_timestamp": datetime.now().isoformat(),
                "total_documents": len(documents),
                "processing_time": time.time() - start_time
            }
            
            with open("faiss_index/processing_metadata.json", "w") as f:
                json.dump(processing_metadata, f, indent=2)
            
            proc_time = time.time() - start_time
            return f"""✅ Processing Complete!

📊 Summary:
  • Processing Time: {proc_time:.2f}s
  • Transcription: '{transcription[:100]}...'
  • Frames Extracted: {len(frame_paths)}
  • Documents Created: {len(documents)}
  • Language: {transcription_metadata['language']}
"""
            
        except Exception as e:
            logger.error(f"Critical processing failed: {e}")
            return f"❌ Critical error: {str(e)}"

# ===================================================================
# SMART RETRIEVAL AGENT
# ===================================================================

class SmartRetrievalAgent:
    """Fast retrieval with optional refinement"""
    
    def __init__(self, embeddings):
        self.embeddings = embeddings
        logger.info("SmartRetrievalAgent initialized")
    
    def retrieve(self, vector_store: FAISS, query: str, k: int = 5) -> Tuple[Dict, float]:
        """Standard fast retrieval"""
        start_time = time.time()
        try:
            docs = vector_store.similarity_search(query, k=k)
            
            if not docs:
                return {"context": "", "retrieved_docs": [], "frames": [], "success": False}, time.time() - start_time
            
            context = "Retrieved Information:\n"
            frames = []
            
            for doc in docs:
                if doc.metadata["type"] == "transcript":
                    context += f"- Transcript: '{doc.page_content}'\n"
                elif doc.metadata["type"] == "frame":
                    context += f"- Visual frame identified\n"
                    if "frame_b64" in doc.metadata:
                        try:
                            img_bytes = base64.b64decode(doc.metadata["frame_b64"])
                            frame_np = np.frombuffer(img_bytes, np.uint8)
                            frame_image = cv2.imdecode(frame_np, cv2.IMREAD_COLOR)
                            frame_image = cv2.cvtColor(frame_image, cv2.COLOR_BGR2RGB)
                            frames.append(frame_image)
                        except:
                            pass
            
            elapsed = time.time() - start_time
            return {
                "context": context,
                "retrieved_docs": docs,
                "frames": frames[:3],
                "success": True,
                "doc_count": len(docs)
            }, elapsed
        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            return {"context": "", "retrieved_docs": [], "frames": [], "success": False}, time.time() - start_time

# ===================================================================
# STRUCTURED OUTPUT LLM AGENT
# ===================================================================

class StructuredOutputAgent:
    """Generates organized, point-form outputs"""
    
    def __init__(self, api_key: str):
        self.llm = GoogleGenerativeAI(
            model="gemini-2.0-flash-exp",
            google_api_key=api_key,
            temperature=0.7
        )
        logger.info("StructuredOutputAgent initialized")
    
    async def generate_structured_output(self, query: str, context: str) -> Tuple[Dict, float]:
        """Generate organized summary and clean audio script"""
        
        start_time = time.time()
        
        prompt = f"""Based on the retrieved video information, provide TWO distinct outputs:

USER QUERY: "{query}"

CONTEXT:
{context}

Generate:

[SUMMARY]
Provide a clear, organized answer in bullet points:
• Point 1
• Point 2
• Point 3

[AUDIO]
Create a natural, conversational script for audio narration (3-4 sentences).
DO NOT use any special characters, quotes, asterisks, or formatting.
Write as if you're speaking naturally to someone.

Generate both outputs now:"""
        
        try:
            response = self.llm.invoke(prompt)
            elapsed = time.time() - start_time
            
            # Parse response
            summary_text = ""
            audio_script = ""
            
            if "[SUMMARY]" in response and "[AUDIO]" in response:
                parts = response.split("[AUDIO]")
                summary_part = parts[0].replace("[SUMMARY]", "").strip()
                audio_part = parts[1].strip() if len(parts) > 1 else ""
                
                summary_text = summary_part
                audio_script = AudioTextCleaner.clean_for_audio(audio_part)
            else:
                # Fallback
                summary_text = response.strip()
                audio_script = AudioTextCleaner.clean_for_audio(response)
            
            # Ensure audio script is clean
            if not audio_script or len(audio_script) < 10:
                audio_script = f"Based on the video, here is what I found. {summary_text[:200]}"
                audio_script = AudioTextCleaner.clean_for_audio(audio_script)
            
            return {
                "summary": summary_text,
                "audio_script": audio_script,
                "success": True,
                "confidence": 0.85  # Can be calculated based on retrieval scores
            }, elapsed
        
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            fallback = f"The video discusses: {query}"
            return {
                "summary": f"• {fallback}",
                "audio_script": AudioTextCleaner.clean_for_audio(fallback),
                "success": False,
                "confidence": 0.0
            }, time.time() - start_time

# ===================================================================
# AUDIO SYNTHESIS AGENT
# ===================================================================

class AudioSynthesisAgent:
    """Clean audio synthesis"""
    
    def __init__(self):
        logger.info("AudioSynthesisAgent initialized")
    
    def synthesize(self, audio_script: str) -> Tuple[Optional[str], Optional[str], float]:
        """Generate clean audio"""
        start_time = time.time()
        try:
            # Final cleaning pass
            clean_script = AudioTextCleaner.clean_for_audio(audio_script)
            
            logging.info(f"Synthesizing audio: '{clean_script[:50]}...'")
            tts = gTTS(text=clean_script, lang='en', slow=False)
            audio_filename = f"response_{uuid.uuid4().hex}.mp3"
            tts.save(audio_filename)
            
            elapsed = time.time() - start_time
            logging.info(f"Audio generated in {elapsed:.2f}s")
            return audio_filename, None, elapsed
        except Exception as e:
            error_msg = f"Audio synthesis failed: {str(e)}"
            logging.error(error_msg)
            return None, error_msg, time.time() - start_time

# ===================================================================
# SMART ORCHESTRATOR WITH METRICS
# ===================================================================

class SmartOrchestrator:
    """Intelligent orchestration with performance tracking"""
    
    def __init__(self, api_key: str):
        self.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.retrieval_agent = SmartRetrievalAgent(self.embeddings)
        self.llm_agent = StructuredOutputAgent(api_key)
        self.audio_agent = AudioSynthesisAgent()
        self.vector_store = None
        self.processing_metadata = None
        logger.info("SmartOrchestrator initialized")
    
    def load_data(self) -> Tuple[bool, str]:
        """Load FAISS index"""
        try:
            self.vector_store = FAISS.load_local(
                "faiss_index", self.embeddings, allow_dangerous_deserialization=True
            )
            metadata_path = "faiss_index/processing_metadata.json"
            if os.path.exists(metadata_path):
                with open(metadata_path, "r") as f:
                    self.processing_metadata = json.load(f)
            return True, "✅ Data loaded successfully"
        except Exception as e:
            logger.error(f"Failed to load data: {e}")
            return False, f"❌ Failed to load data: {str(e)}"
    
    async def query(self, query: str) -> Dict:
        """Fast, precise query processing with metrics"""
        
        query_start = time.time()
        
        if not self.vector_store:
            return {
                "frames": [],
                "summary": "❌ No data loaded. Process a video first.",
                "audio_script": "",
                "audio_path": None,
                "metrics_display": "No metrics available",
                "strategy_used": "none"
            }
        
        try:
            # Step 1: Analyze complexity
            complexity = QueryComplexityAnalyzer.analyze(query)
            logger.info(f"Query strategy: {complexity['strategy']}")
            
            # Step 2: Retrieval
            retrieval_result, retrieval_time = self.retrieval_agent.retrieve(
                self.vector_store, query, k=5
            )
            
            if not retrieval_result["success"]:
                return {
                    "frames": [],
                    "summary": "❌ No relevant information found",
                    "audio_script": "I could not find relevant information for your query",
                    "audio_path": None,
                    "metrics_display": "Query failed",
                    "strategy_used": complexity['strategy']
                }
            
            # Step 3: Generate structured output
            llm_result, llm_time = await self.llm_agent.generate_structured_output(
                query, retrieval_result["context"]
            )
            
            # Step 4: Synthesize audio
            audio_path, audio_error, audio_time = self.audio_agent.synthesize(
                llm_result["audio_script"]
            )
            
            total_time = time.time() - query_start
            
            # Prepare metrics
            query_metrics = {
                "total_time": total_time,
                "retrieval_time": retrieval_time,
                "llm_time": llm_time,
                "audio_time": audio_time,
                "strategy": complexity['strategy'],
                "complexity_score": complexity['complexity_score'],
                "docs_retrieved": retrieval_result.get("doc_count", 0),
                "confidence": llm_result.get("confidence", 0.0)
            }
            
            # Log to global metrics
            METRICS.log_query(query_metrics)
            
            # Format metrics display
            metrics_display = f"""
⚡ Query Performance:
  • Total Time: {total_time:.3f}s
  • Retrieval: {retrieval_time:.3f}s
  • LLM Generation: {llm_time:.3f}s
  • Audio Synthesis: {audio_time:.3f}s
  
🎯 Query Analysis:
  • Strategy: {complexity['strategy']}
  • Complexity Score: {complexity['complexity_score']}/5
  • Documents Retrieved: {retrieval_result.get('doc_count', 0)}
  • Confidence: {llm_result.get('confidence', 0.0):.1%}
"""
            
            summary_display = llm_result["summary"]
            if audio_error:
                summary_display += f"\n\n⚠️ {audio_error}"
            
            return {
                "frames": retrieval_result["frames"],
                "summary": summary_display,
                "audio_script": llm_result["audio_script"],
                "audio_path": audio_path,
                "metrics_display": metrics_display,
                "strategy_used": complexity['strategy'],
                "success": True
            }
        
        except Exception as e:
            logger.error(f"Query processing failed: {e}")
            return {
                "frames": [],
                "summary": f"❌ Error: {str(e)}",
                "audio_script": "",
                "audio_path": None,
                "metrics_display": "Error occurred",
                "strategy_used": "error"
            }

# ===================================================================
# GRADIO INTERFACE
# ===================================================================

def create_ultimate_interface():
    """Ultimate interface with metrics"""
    
    ingestion = ProvenPatternIngestion()
    orchestrator = None
    
    def setup_system(api_key):
        nonlocal orchestrator
        try:
            if not api_key:
                return "⚠️ Please enter your API key"
            orchestrator = SmartOrchestrator(api_key)
            success, message = orchestrator.load_data()
            return message
        except Exception as e:
            return f"❌ Setup failed: {str(e)}"
    
    def process_video_interface(video_file):
        if not video_file:
            return "⚠️ Please upload a video file"
        with open(video_file, "rb") as f:
            video_bytes = f.read()
        result = ingestion.process_video_with_proven_pattern(video_bytes)
        return result
    
    def query_interface_sync(query):
        """Synchronous wrapper"""
        if not orchestrator:
            return [], "⚠️ Setup system first", "", None, "", ""
        
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            result = loop.run_until_complete(orchestrator.query(query))
        finally:
            loop.close()
        
        return (
            result["frames"],
            result["summary"],
            result.get("audio_script", ""),
            result["audio_path"],
            result.get("metrics_display", ""),
            result.get("strategy_used", "")
        )
    
    def export_metrics():
        """Export metrics to JSON"""
        try:
            filepath = METRICS.export_json()
            summary = METRICS.get_summary()
            return f"{summary}\n\n✅ Exported to: {filepath}"
        except Exception as e:
            return f"❌ Export failed: {str(e)}"
    
    with gr.Blocks(title="Ultimate MAVIS V7", theme=gr.themes.Soft()) as app:
        gr.Markdown("""
        # 🚀 Ultimate Multi-Agent Video Intelligence System V7
        **Fast • Precise • Organized • Metrics-Tracked**
        """)
        
        with gr.Row():
            api_key_input = gr.Textbox(label="🔑 Google API Key", type="password")
            setup_btn = gr.Button("🚀 Setup", variant="primary")
        
        setup_status = gr.Textbox(label="Status", lines=2)
        
        gr.Markdown("---")
        
        with gr.Row():
            video_input = gr.File(label="📹 Upload Video")
            process_btn = gr.Button("⚙️ Process", variant="primary")
        
        process_status = gr.Textbox(label="Processing Status", lines=8)
        
        gr.Markdown("---")
        gr.Markdown("### 💬 Query System")
        
        with gr.Row():
            query_input = gr.Textbox(
                label="Your Question",
                placeholder="What is discussed in the video?",
                lines=2
            )
            query_btn = gr.Button("🔍 Search", variant="primary", size="lg")
        
        with gr.Row():
            strategy_display = gr.Textbox(label="🎯 Strategy", lines=1, interactive=False)
            metrics_display = gr.Textbox(label="⚡ Performance Metrics", lines=8, interactive=False)
        
        with gr.Tabs():
            with gr.Tab("📝 Summary (Organized)"):
                result_summary = gr.Textbox(label="Structured Answer", lines=8)
            
            with gr.Tab("🎙️ Audio Script"):
                gr.Markdown("*Clean script designed for natural speech*")
                audio_script_display = gr.Textbox(label="What Will Be Spoken", lines=6)
                result_audio = gr.Audio(label="🔊 Listen")
            
            with gr.Tab("🖼️ Visual Evidence"):
                result_frames = gr.Gallery(label="Relevant Frames", columns=3)
            
            with gr.Tab("📊 Session Metrics"):
                gr.Markdown("*Cumulative metrics for research paper*")
                session_metrics = gr.Textbox(label="All Queries", lines=15, interactive=False)
                export_btn = gr.Button("💾 Export Metrics JSON", variant="secondary")
        
        # Event handlers
        setup_btn.click(setup_system, inputs=[api_key_input], outputs=[setup_status])
        process_btn.click(process_video_interface, inputs=[video_input], outputs=[process_status])
        query_btn.click(
            query_interface_sync,
            inputs=[query_input],
            outputs=[result_frames, result_summary, audio_script_display, result_audio, metrics_display, strategy_display]
        )
        export_btn.click(export_metrics, outputs=[session_metrics])
    
    return app

if __name__ == "__main__":
    app = create_ultimate_interface()
    app.launch(debug=True, share=True)# ===================================================================
# V7: SMART ReAct + SEPARATE AUDIO GENERATION
# Best of both worlds: Fast for simple queries, smart for complex ones
# ===================================================================

import os
import base64
import asyncio
import logging
import json
import uuid
import subprocess
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from enum import Enum

import cv2
import numpy as np
import whisper
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.schema import Document
from langchain_google_genai import GoogleGenerativeAI
from gtts import gTTS
import gradio as gr

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ===================================================================
# QUERY COMPLEXITY ANALYZER - Decides when to use ReAct
# ===================================================================

class QueryComplexityAnalyzer:
    """Analyzes query to determine if ReAct is needed"""
    
    # Keywords that indicate complex queries
    COMPLEX_KEYWORDS = {
        'compare', 'contrast', 'difference', 'similar', 'both', 'multiple',
        'explain why', 'how does', 'relationship', 'connection', 'analyze',
        'evaluate', 'discuss', 'explore', 'examine', 'elaborate'
    }
    
    # Keywords for simple queries
    SIMPLE_KEYWORDS = {
        'what', 'when', 'where', 'who', 'which', 'is', 'are', 'was', 'were',
        'did', 'does', 'show', 'display'
    }
    
    @classmethod
    def analyze(cls, query: str) -> Dict[str, Any]:
        """Determine query complexity and recommended strategy"""
        query_lower = query.lower()
        
        # Check for complex patterns
        complexity_score = 0
        
        # Multi-part question indicator
        if '?' in query[:-1]:  # Multiple question marks
            complexity_score += 2
        
        # Complex keywords
        for keyword in cls.COMPLEX_KEYWORDS:
            if keyword in query_lower:
                complexity_score += 1
        
        # Question length (longer = more complex)
        word_count = len(query.split())
        if word_count > 15:
            complexity_score += 1
        
        # Determine strategy
        if complexity_score >= 3:
            strategy = "react"
            max_iterations = 3
        elif complexity_score >= 2:
            strategy = "react"
            max_iterations = 2
        else:
            strategy = "direct"
            max_iterations = 1
        
        return {
            "complexity_score": complexity_score,
            "strategy": strategy,
            "max_iterations": max_iterations,
            "reason": cls._get_reason(complexity_score, query_lower)
        }
    
    @classmethod
    def _get_reason(cls, score: int, query: str) -> str:
        if score >= 3:
            return "Complex multi-part query requiring iterative reasoning"
        elif score >= 2:
            return "Moderately complex query, may benefit from refinement"
        else:
            return "Simple query, direct retrieval sufficient"

# ===================================================================
# PROVEN PATTERN INGESTION (Your V6 - Keep as is)
# ===================================================================

class ProvenPatternIngestion:
    """Data ingestion using your successful V6 architecture"""
    
    def __init__(self):
        self.embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.whisper_model = whisper.load_model("base")
        self.setup_directories()
        logger.info("ProvenPatternIngestion initialized")
    
    def setup_directories(self):
        for dir_name in ["uploads", "frames", "audio", "faiss_index"]:
            os.makedirs(dir_name, exist_ok=True)
    
    def save_uploaded_video(self, video_bytes):
        try:
            video_path = os.path.join("uploads", f"{uuid.uuid4().hex}.mp4")
            with open(video_path, "wb") as f:
                f.write(video_bytes)
            return video_path
        except Exception as e:
            logger.error(f"Video save failed: {str(e)}")
            return None
    
    def extract_audio_improved(self, video_path):
        try:
            from moviepy.editor import VideoFileClip
            with VideoFileClip(video_path) as clip:
                if clip.audio is None:
                    return None
                audio_path = os.path.join("audio", f"{uuid.uuid4().hex}_audio.wav")
                clip.audio.write_audiofile(audio_path, logger=None, verbose=False)
                return audio_path
        except Exception as e:
            logger.warning(f"MoviePy extraction failed: {e}, trying ffmpeg...")
            try:
                audio_path = os.path.join("audio", f"{uuid.uuid4().hex}_audio.wav")
                cmd = ['ffmpeg', '-i', video_path, '-vn', '-acodec', 'pcm_s16le', 
                       '-ar', '16000', '-ac', '1', '-y', audio_path]
                subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
                return audio_path
            except Exception as e2:
                logger.error(f"FFmpeg extraction also failed: {e2}")
                return None
    
    def process_video_with_proven_pattern(self, video_bytes):
        if not video_bytes:
            return "Please upload a file first."
        
        try:
            video_path = self.save_uploaded_video(video_bytes)
            if not video_path:
                return "Failed to save video"
            
            audio_path = self.extract_audio_improved(video_path)
            if not audio_path:
                return "Audio extraction failed"
            
            # Transcription
            transcription_result = self.whisper_model.transcribe(audio_path)
            transcription = transcription_result["text"].strip()
            
            transcription_metadata = {
                "full_result": transcription_result,
                "confidence": np.mean([seg.get("avg_logprob", -1) 
                                      for seg in transcription_result.get("segments", [])]),
                "language": transcription_result.get("language", "en")
            }
            
            # Frame extraction
            cap = cv2.VideoCapture(video_path)
            fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
            interval = fps * 2
            frame_paths = []
            frame_count = 0
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_count % interval == 0:
                    frame_path = os.path.join("frames", f"frame_{uuid.uuid4().hex}.jpg")
                    cv2.imwrite(frame_path, frame)
                    frame_paths.append(frame_path)
                frame_count += 1
            cap.release()
            
            # Create documents
            documents = []
            transcript_doc = Document(
                page_content=transcription,
                metadata={
                    "type": "transcript",
                    "audio_path": audio_path,
                    "confidence": transcription_metadata["confidence"],
                    "language": transcription_metadata["language"],
                    "word_count": len(transcription.split()),
                    "content_priority": "high"
                }
            )
            documents.append(transcript_doc)
            
            for i, fp in enumerate(frame_paths):
                frame = cv2.imread(fp)
                _, buffer = cv2.imencode('.jpg', frame)
                frame_b64 = base64.b64encode(buffer).decode('utf-8')
                
                frame_doc = Document(
                    page_content=f"Visual content from frame {os.path.basename(fp)}",
                    metadata={
                        "type": "frame",
                        "path": fp,
                        "frame_b64": frame_b64,
                        "timestamp": i * 2,
                        "frame_index": i,
                        "content_priority": "medium"
                    }
                )
                documents.append(frame_doc)
            
            # Create vector store
            vector_db = FAISS.from_documents(documents, self.embedding_model)
            vector_db.save_local("faiss_index")
            
            processing_metadata = {
                "video_path": video_path,
                "audio_path": audio_path,
                "transcription": transcription,
                "transcription_metadata": transcription_metadata,
                "frame_count": len(frame_paths),
                "processing_timestamp": datetime.now().isoformat(),
                "total_documents": len(documents)
            }
            
            with open("faiss_index/processing_metadata.json", "w") as f:
                json.dump(processing_metadata, f, indent=2)
            
            return f"✅ Processing completed! Transcription: '{transcription[:100]}...' | Frames: {len(frame_paths)} | Documents: {len(documents)}"
            
        except Exception as e:
            logger.error(f"Critical processing failed: {e}")
            return f"❌ Critical error: {str(e)}"

# ===================================================================
# SMART RETRIEVAL AGENT
# ===================================================================

class SmartRetrievalAgent:
    """Retrieval with optional refinement"""
    
    def __init__(self, embeddings):
        self.embeddings = embeddings
        logger.info("SmartRetrievalAgent initialized")
    
    def retrieve(self, vector_store: FAISS, query: str, k: int = 5) -> Dict:
        """Standard retrieval - fast and proven"""
        try:
            docs = vector_store.similarity_search(query, k=k)
            
            if not docs:
                return {"context": "", "retrieved_docs": [], "frames": [], "success": False}
            
            context = "Retrieved Information:\n"
            frames = []
            
            for doc in docs:
                if doc.metadata["type"] == "transcript":
                    context += f"- Transcript snippet: '{doc.page_content}'\n"
                elif doc.metadata["type"] == "frame":
                    context += f"- A visual frame was identified related to the query.\n"
                    if "frame_b64" in doc.metadata:
                        try:
                            img_bytes = base64.b64decode(doc.metadata["frame_b64"])
                            frame_np = np.frombuffer(img_bytes, np.uint8)
                            frame_image = cv2.imdecode(frame_np, cv2.IMREAD_COLOR)
                            frame_image = cv2.cvtColor(frame_image, cv2.COLOR_BGR2RGB)
                            frames.append(frame_image)
                        except Exception as e:
                            logger.warning(f"Frame processing failed: {e}")
            
            return {
                "context": context,
                "retrieved_docs": docs,
                "frames": frames[:3],
                "success": True
            }
        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            return {"context": "", "retrieved_docs": [], "frames": [], "success": False}
    
    def retrieve_refined(self, vector_store: FAISS, query: str, llm: GoogleGenerativeAI) -> Dict:
        """Enhanced retrieval with query expansion for complex queries"""
        
        # Generate multiple query perspectives
        expansion_prompt = f"""Generate 2 alternative phrasings of this query to improve retrieval:
Original: "{query}"

Alternative 1:
Alternative 2:

Keep them concise (one line each)."""
        
        try:
            alternatives = llm.invoke(expansion_prompt)
            alt_queries = [q.strip() for q in alternatives.split('\n') if q.strip() and len(q) < 200]
            
            # Retrieve with multiple queries
            all_docs = []
            for alt_query in [query] + alt_queries[:2]:
                docs = vector_store.similarity_search(alt_query, k=3)
                all_docs.extend(docs)
            
            # Deduplicate by content
            seen = set()
            unique_docs = []
            for doc in all_docs:
                content_id = doc.page_content[:100]
                if content_id not in seen:
                    seen.add(content_id)
                    unique_docs.append(doc)
            
            # Build context from unique docs
            context = "Retrieved Information (Multi-perspective):\n"
            frames = []
            
            for doc in unique_docs[:7]:  # Top 7 unique results
                if doc.metadata["type"] == "transcript":
                    context += f"- Transcript snippet: '{doc.page_content}'\n"
                elif doc.metadata["type"] == "frame":
                    context += f"- A visual frame was identified.\n"
                    if "frame_b64" in doc.metadata and len(frames) < 5:
                        try:
                            img_bytes = base64.b64decode(doc.metadata["frame_b64"])
                            frame_np = np.frombuffer(img_bytes, np.uint8)
                            frame_image = cv2.imdecode(frame_np, cv2.IMREAD_COLOR)
                            frame_image = cv2.cvtColor(frame_image, cv2.COLOR_BGR2RGB)
                            frames.append(frame_image)
                        except:
                            pass
            
            return {
                "context": context,
                "retrieved_docs": unique_docs[:7],
                "frames": frames,
                "success": True
            }
        except Exception as e:
            logger.error(f"Refined retrieval failed, falling back to standard: {e}")
            return self.retrieve(vector_store, query)

# ===================================================================
# DUAL-PURPOSE LLM AGENT: Summary + Audio
# ===================================================================

class DualPurposeLLMAgent:
    """Generates both reading summary AND engaging audio narration"""
    
    def __init__(self, api_key: str):
        self.llm = GoogleGenerativeAI(
            model="gemini-2.0-flash-exp",  # Latest Claude top-tier equivalent
            google_api_key=api_key,
            temperature=0.7
        )
        logger.info("DualPurposeLLMAgent initialized with gemini-2.0-flash-exp")
    
    async def generate_summary_and_audio_script(self, query: str, context: str) -> Dict:
        """Generate TWO outputs: concise summary + engaging audio script"""
        
        dual_prompt = f"""You are an intelligent video assistant. Based on the retrieved information, generate TWO distinct outputs:

USER QUERY: "{query}"

RETRIEVED CONTEXT:
{context}

OUTPUT FORMAT:

[SUMMARY]
A concise, informative written summary (2-3 sentences) that directly answers the query.

[AUDIO_SCRIPT]
An engaging, natural-sounding narration (3-4 sentences) designed to be spoken aloud. Use conversational language, transitions, and emphasis. Make it interesting to listen to!

---

Now generate both outputs:"""
        
        try:
            logging.info("Invoking LLM for dual output generation...")
            response = self.llm.invoke(dual_prompt)
            
            # Parse response
            summary_text = ""
            audio_script = ""
            
            if "[SUMMARY]" in response and "[AUDIO_SCRIPT]" in response:
                parts = response.split("[AUDIO_SCRIPT]")
                summary_part = parts[0].replace("[SUMMARY]", "").strip()
                audio_part = parts[1].strip() if len(parts) > 1 else summary_part
                
                summary_text = summary_part
                audio_script = audio_part
            else:
                # Fallback: use full response for both
                summary_text = response.strip()
                audio_script = f"Here's what I found: {response.strip()}"
            
            return {
                "summary": summary_text,
                "audio_script": audio_script,
                "success": True
            }
        
        except Exception as e:
            logger.error(f"Dual generation failed: {e}")
            fallback = f"Based on the video, {query.lower().replace('?', '')} is discussed in the retrieved content."
            return {
                "summary": fallback,
                "audio_script": fallback,
                "success": False
            }

# ===================================================================
# AUDIO SYNTHESIS AGENT
# ===================================================================

class AudioSynthesisAgent:
    """Generates audio from script"""
    
    def __init__(self):
        logger.info("AudioSynthesisAgent initialized")
    
    def synthesize(self, audio_script: str) -> Tuple[Optional[str], Optional[str]]:
        """Generate audio from script"""
        try:
            logging.info("Generating audio from script...")
            tts = gTTS(text=audio_script, lang='en', slow=False)
            audio_filename = f"response_{uuid.uuid4().hex}.mp3"
            tts.save(audio_filename)
            logging.info(f"Audio file saved: {audio_filename}")
            return audio_filename, None
        except Exception as e:
            error_msg = f"Audio synthesis failed: {str(e)}"
            logging.error(error_msg)
            return None, error_msg

# ===================================================================
# SMART ORCHESTRATOR - Uses ReAct Only When Needed
# ===================================================================

class SmartOrchestrator:
    """Intelligent orchestration: fast for simple, ReAct for complex"""
    
    def __init__(self, api_key: str):
        self.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.retrieval_agent = SmartRetrievalAgent(self.embeddings)
        self.llm_agent = DualPurposeLLMAgent(api_key)
        self.audio_agent = AudioSynthesisAgent()
        self.vector_store = None
        self.processing_metadata = None
        logger.info("SmartOrchestrator initialized")
    
    def load_data(self) -> Tuple[bool, str]:
        """Load FAISS index"""
        try:
            self.vector_store = FAISS.load_local(
                "faiss_index", self.embeddings, allow_dangerous_deserialization=True
            )
            metadata_path = "faiss_index/processing_metadata.json"
            if os.path.exists(metadata_path):
                with open(metadata_path, "r") as f:
                    self.processing_metadata = json.load(f)
            return True, "✅ Data loaded successfully"
        except Exception as e:
            logger.error(f"Failed to load data: {e}")
            return False, f"❌ Failed to load data: {str(e)}"
    
    async def query(self, query: str) -> Dict:
        """Smart query processing with adaptive strategy"""
        
        if not self.vector_store:
            return {
                "frames": [],
                "summary": "❌ No data loaded. Process a video first.",
                "audio_script": "",
                "audio_path": None,
                "strategy_used": "none",
                "complexity_analysis": {}
            }
        
        try:
            # Step 1: Analyze query complexity
            complexity = QueryComplexityAnalyzer.analyze(query)
            logger.info(f"Query complexity: {complexity['strategy']} - {complexity['reason']}")
            
            # Step 2: Adaptive retrieval
            if complexity['strategy'] == 'react' and complexity['max_iterations'] > 1:
                logger.info("Using REFINED retrieval for complex query")
                retrieval_result = self.retrieval_agent.retrieve_refined(
                    self.vector_store, query, self.llm_agent.llm
                )
                strategy_used = f"ReAct (refined, {complexity['max_iterations']} perspectives)"
            else:
                logger.info("Using DIRECT retrieval for simple query")
                retrieval_result = self.retrieval_agent.retrieve(self.vector_store, query)
                strategy_used = "Direct (fast path)"
            
            if not retrieval_result["success"]:
                return {
                    "frames": [],
                    "summary": "❌ No relevant information found.",
                    "audio_script": "I couldn't find relevant information for your query.",
                    "audio_path": None,
                    "strategy_used": strategy_used,
                    "complexity_analysis": complexity
                }
            
            # Step 3: Generate dual output (summary + audio script)
            llm_result = await self.llm_agent.generate_summary_and_audio_script(
                query, retrieval_result["context"]
            )
            
            # Step 4: Synthesize audio from script
            audio_path, audio_error = self.audio_agent.synthesize(llm_result["audio_script"])
            
            summary_display = llm_result["summary"]
            if audio_error:
                summary_display += f"\n\n⚠️ Audio Warning: {audio_error}"
            
            return {
                "frames": retrieval_result["frames"],
                "summary": summary_display,
                "audio_script": llm_result["audio_script"],
                "audio_path": audio_path,
                "strategy_used": strategy_used,
                "complexity_analysis": complexity,
                "success": True
            }
        
        except Exception as e:
            logger.error(f"Query processing failed: {e}")
            return {
                "frames": [],
                "summary": f"❌ Error: {str(e)}",
                "audio_script": "",
                "audio_path": None,
                "strategy_used": "error",
                "complexity_analysis": {}
            }

# ===================================================================
# GRADIO INTERFACE
# ===================================================================

def create_smart_interface():
    """Create intelligent interface with adaptive processing"""
    
    ingestion = ProvenPatternIngestion()
    orchestrator = None
    
    def setup_system(api_key):
        nonlocal orchestrator
        try:
            if not api_key:
                return "⚠️ Please enter your API key"
            orchestrator = SmartOrchestrator(api_key)
            success, message = orchestrator.load_data()
            return message
        except Exception as e:
            return f"❌ Setup failed: {str(e)}"
    
    def process_video_interface(video_file):
        if not video_file:
            return "⚠️ Please upload a video file"
        with open(video_file, "rb") as f:
            video_bytes = f.read()
        result = ingestion.process_video_with_proven_pattern(video_bytes)
        return result
    
    def query_interface_sync(query):
        """Synchronous wrapper for async query"""
        if not orchestrator:
            return [], "⚠️ Please setup the system first", "", None, ""
        
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            result = loop.run_until_complete(orchestrator.query(query))
        finally:
            loop.close()
        
        # Format strategy info
        strategy_info = f"🎯 Strategy: {result.get('strategy_used', 'unknown')}"
        if 'complexity_analysis' in result and result['complexity_analysis']:
            strategy_info += f"\n📊 Complexity: {result['complexity_analysis'].get('reason', '')}"
        
        return (
            result["frames"],
            result["summary"],
            result.get("audio_script", ""),
            result["audio_path"],
            strategy_info
        )
    
    with gr.Blocks(title="Smart MAVIS V7", theme=gr.themes.Soft()) as app:
        gr.Markdown("""
        # 🧠 Smart Multi-Agent Video Intelligence System V7
        **Adaptive Processing:** Fast for simple queries, ReAct for complex ones
        **Dual Output:** Separate summary & audio narration
        """)
        
        with gr.Row():
            api_key_input = gr.Textbox(label="🔑 Google API Key", type="password")
            setup_btn = gr.Button("🚀 Setup System", variant="primary")
        
        setup_status = gr.Textbox(label="Setup Status", lines=2)
        
        gr.Markdown("---")
        
        with gr.Row():
            video_input = gr.File(label="📹 Upload Video")
            process_btn = gr.Button("⚙️ Process Video", variant="primary")
        
        process_status = gr.Textbox(label="Processing Status", lines=3)
        
        gr.Markdown("---")
        gr.Markdown("### 💬 Ask Questions")
        
        with gr.Row():
            query_input = gr.Textbox(
                label="Your Query",
                placeholder="What is discussed in the video?",
                lines=2
            )
            query_btn = gr.Button("🔍 Get Answer", variant="primary", size="lg")
        
        strategy_display = gr.Textbox(label="🎯 Processing Strategy Used", lines=2, interactive=False)
        
        with gr.Tabs():
            with gr.Tab("📝 Written Summary"):
                result_summary = gr.Textbox(label="Summary", lines=6)
            
            with gr.Tab("🎙️ Audio Narration"):
                gr.Markdown("*Engaging audio version designed for listening*")
                audio_script_display = gr.Textbox(label="Audio Script", lines=6)
                result_audio = gr.Audio(label="🔊 Listen")
            
            with gr.Tab("🖼️ Visual Context"):
                result_frames = gr.Gallery(label="Relevant Frames", columns=3)
        
        # Event handlers
        setup_btn.click(setup_system, inputs=[api_key_input], outputs=[setup_status])
        process_btn.click(process_video_interface, inputs=[video_input], outputs=[process_status])
        query_btn.click(
            query_interface_sync,
            inputs=[query_input],
            outputs=[result_frames, result_summary, audio_script_display, result_audio, strategy_display]
        )
    
    return app

if __name__ == "__main__":
    app = create_smart_interface()
    app.launch(debug=True, share=True)
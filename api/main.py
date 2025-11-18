"""
Makoto v5 API Layer
FastAPI service that handles broker registration and message routing
"""

import asyncio
import json
import logging
import os
import uuid
from datetime import datetime
from typing import Dict, Any, Optional
from contextlib import asynccontextmanager

import redis.asyncio as redis
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from celery import Celery

from api.broker_client import BrokerWebSocketClient
from api.graph_states_routes import router as graph_states_router
from utils.hmac_auth import add_hmac_to_request

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ===========================
# Configuration
# ===========================

CONTAINER_BROKER_URL = os.getenv("CONTAINER_BROKER_URL", "http://localhost:8080")

# Docker environment detection and URL translation
# Check if we're running in Docker container
if os.path.exists("/.dockerenv") or os.getenv("DOCKER_CONTAINER"):
    # Replace localhost with host.docker.internal for Docker Desktop
    if "localhost" in CONTAINER_BROKER_URL or "127.0.0.1" in CONTAINER_BROKER_URL:
        CONTAINER_BROKER_URL = CONTAINER_BROKER_URL.replace("localhost", "host.docker.internal")
        CONTAINER_BROKER_URL = CONTAINER_BROKER_URL.replace("127.0.0.1", "host.docker.internal")
        logger.info(f"Docker environment detected: Broker URL translated to {CONTAINER_BROKER_URL}")

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")

# Service binding configuration (what address the service listens on)
API_HOST = os.getenv("API_HOST", "0.0.0.0")  # Bind to all interfaces
API_PORT = int(os.getenv("API_PORT", "8000"))

# Registration configuration (how broker can reach this agent)
AGENT_IP = os.getenv("AGENT_IP", "localhost")  # IP for broker to access this agent
AGENT_PORT = int(os.getenv("AGENT_PORT", API_PORT))  # Port for broker to access (defaults to API_PORT)

# Agent identification - use fixed ID from environment variable
AGENT_ID = os.getenv("AGENT_ID", "makoto_v5_agent_001")
AGENT_NAME = os.getenv("AGENT_NAME", "Makoto v5")
AGENT_TYPE = os.getenv("AGENT_TYPE", "makoto")
AGENT_VERSION = os.getenv("AGENT_VERSION", "5.0.0")
AGENT_DESCRIPTION = os.getenv("AGENT_DESCRIPTION", "Makoto v5 - Graph-based conversational AI")

# ===========================
# Models
# ===========================

class ChatRequest(BaseModel):
    """Direct chat request model for testing"""
    user_id: str
    message: str
    voice_response: bool = False
    lipsync: bool = False
    image_description: Optional[str] = None  # Base64-encoded image data string (e.g., data:image/jpeg;base64,....)
    context: Optional[Dict[str, Any]] = None


class ChatResponse(BaseModel):
    """Chat response model"""
    execution_id: str
    status: str
    message: Optional[str] = None


# ===========================
# Global State
# ===========================

class AppState:
    """Application state management"""
    def __init__(self):
        self.redis_client: Optional[redis.Redis] = None
        self.broker_client: Optional[BrokerWebSocketClient] = None
        self.celery_app: Optional[Celery] = None
        self.registered: bool = False
        self.active_executions: Dict[str, Dict] = {}  # execution_id -> {user_id, started_at}
        self.redis_listener_task: Optional[asyncio.Task] = None

state = AppState()


# ===========================
# Broker Integration
# ===========================

async def register_with_broker():
    """Register this agent with the broker"""
    import aiohttp
    
    try:
        async with aiohttp.ClientSession() as session:
            # Step 1: Register agent
            registration_data = {
                "agent_id": AGENT_ID,
                "agent_name": AGENT_NAME,
                "agent_type": AGENT_TYPE,
                "agent_version": AGENT_VERSION,
                "internal_ip": AGENT_IP,  # Use AGENT_IP for registration (how broker can reach us)
                "port": AGENT_PORT,  # Use AGENT_PORT for registration
                "agent_description": AGENT_DESCRIPTION,
                "capabilities": {
                    "supports_streaming": True,
                    "supports_voice": True,
                    "supports_images": True,
                    "supports_memory": True,
                    "max_context_length": 8192,
                    "monitoring": True  # Enable monitoring capability for Redis Monitor
                },
                "host_info": {
                    "hostname": os.uname().nodename if hasattr(os, 'uname') else "unknown",
                    "python_version": "3.11"
                },
                "timestamp": None  # Optional field in broker's model
            }
            
            logger.info(f"Registering agent {AGENT_ID} with broker at {CONTAINER_BROKER_URL}")
            
            # Add HMAC headers for registration
            register_url = f"{CONTAINER_BROKER_URL}/agents/register"
            headers = add_hmac_to_request("POST", register_url, body=registration_data)
            
            async with session.post(
                register_url,
                json=registration_data,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=10)
            ) as resp:
                if resp.status != 200:
                    raise Exception(f"Registration failed: {await resp.text()}")
                result = await resp.json()
                logger.info(f"Registration response: {result}")
            
            # Step 2: Confirm registration (agent_id as query parameter)
            confirm_url = f"{CONTAINER_BROKER_URL}/agents/registration_confirmation?agent_id={AGENT_ID}"
            headers = add_hmac_to_request("POST", confirm_url)
            
            async with session.post(
                confirm_url,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=10)
            ) as resp:
                if resp.status != 200:
                    raise Exception(f"Confirmation failed: {await resp.text()}")
                result = await resp.json()
                logger.info(f"Confirmation response: {result}")
            
            state.registered = True
            logger.info(f"✅ Successfully registered agent {AGENT_ID}")
            
    except Exception as e:
        logger.error(f"❌ Failed to register with broker: {e}")
        raise


async def handle_broker_message(data: Dict[str, Any]):
    """Handle messages received from broker via WebSocket"""
    message_type = data.get("type")
    
    logger.info(f"📨 Broker message: {message_type}")
    
    if message_type == "connected":
        logger.info(f"✅ Broker confirmed connection: {data}")
    
    elif message_type == "heartbeat":
        # Respond to heartbeat
        if state.broker_client:
            await state.broker_client.send_message({"type": "heartbeat_ack"})
    
    elif message_type == "chat_message":
        # User message from broker - trigger graph execution
        await handle_user_message(data)
    
    else:
        logger.debug(f"Unhandled message type: {message_type}")


async def handle_user_message(data: Dict[str, Any]):
    """Handle user message from broker"""
    # Extract user info and message content
    user_id = data.get("user_id")
    user_input = data.get("content", data.get("user_input", data.get("message", "")))
    
    # Extract conversation_id from original_message or top level
    original_message = data.get("original_message", {})
    conversation_id = original_message.get("conversation_id", data.get("conversation_id"))
    
    # Extract voice_response and image_description from original_message or top level
    voice_response_raw = original_message.get("voice_response", data.get("voice_response", False))

    # Ensure voice_response is boolean
    if isinstance(voice_response_raw, str):
        voice_response = voice_response_raw.lower() in ['true', '1', 'yes']
    else:
        voice_response = bool(voice_response_raw)

    # Extract lipsync from original_message or top level
    lipsync_raw = original_message.get("lipsync", data.get("lipsync", False))

    # Ensure lipsync is boolean
    if isinstance(lipsync_raw, str):
        lipsync = lipsync_raw.lower() in ['true', '1', 'yes']
    else:
        lipsync = bool(lipsync_raw)

    # NOTE: image_description is expected to be a Base64-encoded image payload string
    image_description = original_message.get("image_description", data.get("image_description"))

    logger.info(f"💬 User message from {user_id}: {user_input[:50]}...")
    logger.info(f"    └─ conversation_id: {conversation_id}")
    logger.info(f"    └─ voice_response: {voice_response} (type: {type(voice_response).__name__})")
    logger.info(f"    └─ lipsync: {lipsync} (type: {type(lipsync).__name__})")
    logger.info(f"    └─ image_description: {bool(image_description)}")

    # 🔍 DEBUG: 追踪 lipsync 参数传递
    logger.warning(f"🔍 [LIPSYNC-TRACE] API main.py: Sending to Celery task - lipsync={lipsync}")

    # Trigger graph execution via Celery
    task = state.celery_app.send_task(
        'graph_worker.process_graph',
        args=[
            user_id,
            user_input,
            voice_response,
            lipsync,
            image_description,
            conversation_id,  # Pass conversation_id to graph worker
            {}  # context - empty for pure cold start
        ],
        queue='graph_worker'  # Explicitly specify the graph_worker queue
    )

    # 🔍 DEBUG: 确认发送的参数
    logger.warning(f"🔍 [LIPSYNC-TRACE] API main.py: Celery task args = {task.args if hasattr(task, 'args') else 'N/A'}")
    
    execution_id = task.id
    
    # Send execution started notification to broker
    if state.broker_client:
        await state.broker_client.send_message({
            "type": "execution_started",
            "user_id": user_id,
            "execution_id": execution_id,
            "timestamp": datetime.now().isoformat()
        })
    
    # Store execution info for tracking (temporary, in-memory only)
    state.active_executions[execution_id] = {
        "user_id": user_id,
        "started_at": datetime.now().isoformat()
    }
    
    logger.info(f"🚀 Started graph execution {execution_id} for user {user_id}")


async def start_broker_connection():
    """Start and maintain WebSocket connection to broker"""
    if not state.registered:
        logger.warning("Cannot start WebSocket - agent not registered")
        return
    
    # Convert HTTP URL to WebSocket URL
    ws_url = CONTAINER_BROKER_URL.replace('http://', 'ws://').replace('https://', 'wss://')
    ws_url = f"{ws_url}/ws/agent/{AGENT_ID}"
    
    logger.info(f"Connecting to broker WebSocket: {ws_url}")
    
    state.broker_client = BrokerWebSocketClient(
        broker_url=ws_url,
        agent_id=AGENT_ID,
        on_message_callback=handle_broker_message,
        reconnect_interval=5,
        max_reconnect_attempts=-1  # Infinite reconnection attempts like v4
    )
    
    # Start WebSocket client (will run until disconnected)
    asyncio.create_task(state.broker_client.start())
    
    # Start periodic execution stats updater
    asyncio.create_task(update_execution_stats_periodically())


# ===========================
# Redis Event Handling
# ===========================

async def redis_event_listener():
    """Listen for events from Graph Worker via Redis pub/sub"""
    pubsub = state.redis_client.pubsub()
    
    # Subscribe to all graph events
    await pubsub.psubscribe("graph:*:*:*")
    
    logger.info("📡 Started Redis event listener")
    
    try:
        async for message in pubsub.listen():
            if message["type"] == "pmessage":
                channel = message["channel"]
                data = message["data"]
                
                # Decode if bytes
                if isinstance(channel, bytes):
                    channel = channel.decode()
                if isinstance(data, bytes):
                    data = data.decode()
                
                # Parse channel: graph:{user_id}:{execution_id}:{event_type}
                parts = channel.split(":")
                if len(parts) >= 4:
                    user_id = parts[1]
                    execution_id = parts[2]
                    event_type = parts[3]
                    
                    try:
                        event_data = json.loads(data)
                    except:
                        event_data = {}
                    
                    await handle_graph_event(user_id, execution_id, event_type, event_data)
                    
    except asyncio.CancelledError:
        logger.info("Redis listener cancelled")
    except Exception as e:
        logger.error(f"Redis listener error: {e}")
    finally:
        await pubsub.unsubscribe()
        await pubsub.close()


async def handle_graph_event(user_id: str, execution_id: str, event_type: str, data: Dict[str, Any]):
    """Handle events from graph worker"""
    logger.debug(f"📊 Graph event: {event_type} for execution {execution_id}")
    
    # All events now include user_id and execution_id for routing
    # No need for session mapping
    
    # Handle different event types
    if event_type == "start":
        # Graph execution started
        logger.info(f"Graph started for user {user_id}, execution {execution_id}")
        
        # Send stream_start event to client
        if state.broker_client:
            await state.broker_client.send_message({
                "type": "stream_start",
                "user_id": user_id,
                "execution_id": execution_id,
                "timestamp": datetime.now().isoformat()
            })
    
    elif event_type == "token_stream":
        # Handle token stream events from ego_node
        token = data.get("token", "")
        response_id = data.get("response_id")
        is_final = data.get("is_final", False)
        metadata = data.get("metadata", {})
        
        # Log token streaming
        if is_final:
            logger.info(f"🔚 Token stream ended for user {user_id}, total tokens: {metadata.get('total_tokens', 0)}")
        elif metadata.get("token_index", 0) == 1:
            logger.info(f"🚀 Token stream started for user {user_id}")
        
        # Forward token to broker/client
        if state.broker_client:
            await state.broker_client.send_message({
                "type": "token",
                "user_id": user_id,
                "execution_id": execution_id,
                "content": token,
                "response_id": response_id,
                "is_final": is_final,
                "metadata": metadata
            })
    
    elif event_type == "audio_stream":
        # Handle audio stream events from TTS
        audio_type = data.get('type', 'unknown')
        logger.info(f"🔊 Forwarding {audio_type} for user {user_id}, sentence #{data.get('sentence_index')}, response_id: {data.get('response_id')}")
        
        # Forward audio events to broker/client with correct type
        if state.broker_client:
            # Map the event data based on type
            if audio_type == 'audio_init':
                await state.broker_client.send_message({
                    "type": "audio_init",
                    "user_id": user_id,
                    "execution_id": execution_id,
                    "idx": data.get("sentence_index", 0) if data.get("sentence_index") is not None else 0,  # Client expects 'idx', default to 0
                    "response_id": data.get("response_id"),
                    "fmt": data.get("format", "wav"),
                    "sample_rate": data.get("sample_rate", 24000),
                    "timestamp": data.get("timestamp")
                })
            elif audio_type == 'audio_chunk':
                sentence_idx = data.get("sentence_index")
                if sentence_idx is None:
                    logger.warning(f"⚠️ audio_chunk missing sentence_index, defaulting to 0 (response_id: {data.get('response_id')})")
                    sentence_idx = 0

                # Build message with core fields
                message = {
                    "type": "audio_chunk",
                    "user_id": user_id,
                    "execution_id": execution_id,
                    "idx": sentence_idx,  # Client expects 'idx'
                    "response_id": data.get("response_id"),
                    "data": data.get("audio_data"),  # Client expects 'data'
                    "timestamp": data.get("timestamp")
                }

                # 🆕 Add animation data if present (when lipsync=true)
                if "lipsync_data" in data:
                    message["lipsync_data"] = data["lipsync_data"]
                if "animation_data" in data:
                    message["animation_data"] = data["animation_data"]
                if "expression_data" in data:
                    message["expression_data"] = data["expression_data"]
                if "metadata" in data:
                    message["metadata"] = data["metadata"]

                await state.broker_client.send_message(message)
            elif audio_type == 'audio_end':
                await state.broker_client.send_message({
                    "type": "audio_end",
                    "user_id": user_id,
                    "execution_id": execution_id,
                    "idx": data.get("sentence_index", 0) if data.get("sentence_index") is not None else 0,  # Client expects 'idx', default to 0
                    "response_id": data.get("response_id"),
                    "duration_ms": data.get("duration_ms"),
                    "timestamp": data.get("timestamp")
                })
    
    elif event_type == "new_execution":
        # Handle new execution notification from task_followup
        new_exec_id = data.get("new_execution_id")
        original_exec_id = data.get("original_execution_id")
        reason = data.get("reason")
        task_id = data.get("task_id")

        logger.info(f"🔄 New execution created: {new_exec_id} from {original_exec_id}, reason: {reason}, task: {task_id}")

        # Forward new_execution event to broker/client
        if state.broker_client:
            await state.broker_client.send_message({
                "type": "new_execution",
                "user_id": user_id,
                "original_execution_id": original_exec_id,
                "new_execution_id": new_exec_id,
                "task_id": task_id,
                "reason": reason,
                "timestamp": datetime.now().isoformat()
            })
            logger.info(f"📢 Forwarded new_execution event to broker for user {user_id}")

    elif event_type == "node_complete":
        # Node completed
        node_name = data.get("node", "unknown")
        logger.info(f"Node '{node_name}' completed for user {user_id}, execution {execution_id})")

        # Send node_complete event to client
        if state.broker_client:
            node_output = data.get("node_output", {})
            # Check if this node has streaming response
            has_streaming = any(
                key.startswith('response_') 
                for key in node_output.keys()
            )
            
            await state.broker_client.send_message({
                "type": "node_complete",
                "user_id": user_id,
                "execution_id": execution_id,
                "node": node_name,
                "has_streaming": has_streaming,
                "timestamp": datetime.now().isoformat()
            })
        
        # Don't send debug messages - let actual nodes handle their own streaming
        # if state.broker_client and node_name == "memory":
        #     await state.broker_client.send_message({
        #         "type": "token",
        #         "session_id": session_id,
        #         "content": "[Retrieving memories...]\n"
        #     })
    
    elif event_type == "complete":
        # Graph execution completed
        logger.info(f"✅ Graph completed for user {user_id}, execution {execution_id}")
        
        # Send stream_end event first
        if state.broker_client:
            await state.broker_client.send_message({
                "type": "stream_end",
                "user_id": user_id,
                "execution_id": execution_id,
                "timestamp": datetime.now().isoformat()
            })
            
            # Also send execution_complete event
            await state.broker_client.send_message({
                "type": "execution_complete",
                "user_id": user_id,
                "execution_id": execution_id,
                "status": "completed",
                "timestamp": datetime.now().isoformat()
            })
        
        # Extract response from final state
        final_state = data.get("final_state", {})
        
        # Check if ego_node has already sent a response via streaming
        ego_output = final_state.get("ego_node", {})
        response_dict = ego_output.get("response", {}) or final_state.get("response", {})
        has_streaming_response = response_dict.get("is_streaming", False)
        
        # Only send a fallback response if ego_node didn't stream anything
        if not has_streaming_response:
            # Check if there's a non-streaming response from ego_node
            response_text = response_dict.get("response_text", "")
            
            if response_text:
                # Send the ego response if it exists but wasn't streamed
                await state.broker_client.send_message({
                    "type": "response",
                    "user_id": user_id,
                    "execution_id": execution_id,
                    "content": response_text
                })
            else:
                # Only send error message if there's truly no response
                logger.warning(f"No response generated for user {user_id}, execution {execution_id}")
                await state.broker_client.send_message({
                    "type": "response",
                    "user_id": user_id,
                    "execution_id": execution_id,
                    "content": "Sorry, an error occurred while processing your message."
                })
        
        # Always send turn_done
        if state.broker_client:
            await state.broker_client.send_message({
                "type": "turn_done",
                "user_id": user_id,
                "execution_id": execution_id,
                "content": {
                    "pending_tasks": [],
                    "dialog_pending": 0
                }
            })
        
        # Schedule execution cleanup after delay to allow audio events to complete
        # Keep execution info for 30 seconds to allow async audio processing
        async def cleanup_execution_after_delay(exec_id: str, delay: int = 30):
            await asyncio.sleep(delay)
            if exec_id in state.active_executions:
                logger.info(f"🧹 Cleaning up execution {exec_id} after {delay}s delay")
                del state.active_executions[exec_id]
        
        asyncio.create_task(cleanup_execution_after_delay(execution_id))
    
    elif event_type == "all_audio_complete":
        # All audio sentences have been completed
        logger.info(f"🎵 All audio complete for user {user_id}, execution {execution_id}")
        
        # Forward the completion signal to the client
        if state.broker_client:
            await state.broker_client.send_message({
                "type": "all_audio_complete",
                "user_id": user_id,
                "execution_id": execution_id,
                "timestamp": data.get("timestamp", datetime.now().timestamp())
            })
    
    elif event_type == "error":
        # Handle error
        error_msg = data.get("error", "Unknown error")
        logger.error(f"❌ Graph error for user {user_id}, execution {execution_id}: {error_msg}")
        
        if state.broker_client:
            await state.broker_client.send_message({
                "type": "response",
                "user_id": user_id,
                "execution_id": execution_id,
                "content": f"Error: {error_msg}"
            })
            
            await state.broker_client.send_message({
                "type": "turn_done",
                "user_id": user_id,
                "execution_id": execution_id
            })
        
        # Clean up execution
        if execution_id in state.active_executions:
            del state.active_executions[execution_id]


# ===========================
# Lifespan Management
# ===========================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan management"""
    logger.info("🚀 Starting Makoto v5 API...")
    
    try:
        # Initialize Redis
        state.redis_client = await redis.from_url(REDIS_URL, decode_responses=False)
        logger.info("✅ Connected to Redis")
        
        # Initialize Celery
        state.celery_app = Celery(
            'graph_worker',
            broker=os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/0"),
            backend=os.getenv("CELERY_RESULT_BACKEND", "redis://localhost:6379/1")
        )
        logger.info("✅ Initialized Celery")
        
        # Register with broker
        await register_with_broker()
        
        # Start Redis event listener
        state.redis_listener_task = asyncio.create_task(redis_event_listener())
        
        # Start WebSocket connection to broker after a short delay
        await asyncio.sleep(1)  # Give time for registration to complete
        asyncio.create_task(start_broker_connection())
        
        logger.info("✅ Makoto v5 API ready")
        
        yield
        
    finally:
        # Cleanup
        logger.info("🛑 Shutting down Makoto v5 API...")
        
        # Cancel Redis listener
        if state.redis_listener_task:
            state.redis_listener_task.cancel()
            await asyncio.sleep(0.1)
        
        # Close WebSocket
        if state.broker_client:
            await state.broker_client.disconnect()
        
        # Close Redis
        if state.redis_client:
            await state.redis_client.close()
        
        logger.info("👋 Shutdown complete")


# ===========================
# FastAPI App
# ===========================

app = FastAPI(
    title="Makoto v5 API",
    version=AGENT_VERSION,
    description="Graph-based conversational AI agent",
    lifespan=lifespan
)

# Include routers
app.include_router(graph_states_router)

# ===========================
# HTTP Endpoints
# ===========================

@app.get("/")
async def root():
    """Root endpoint - service status"""
    return {
        "service": "Makoto v5 API",
        "version": AGENT_VERSION,
        "agent_id": AGENT_ID,
        "status": {
            "registered": state.registered,
            "redis_connected": state.redis_client is not None,
            "broker_connected": state.broker_client and state.broker_client.is_connected,
            "active_sessions": len(state.active_sessions)
        },
        "timestamp": datetime.now().isoformat()
    }


@app.post("/podcast/generate")
async def generate_podcast(request: dict):
    """
    Generate AI podcast based on keywords
    Triggers a Celery task for podcast generation
    """
    try:
        if not state.celery_app:
            raise HTTPException(status_code=503, detail="Celery not initialized")
        
        user_id = request.get("user_id")
        keywords = request.get("keywords", [])
        
        if not user_id or not keywords:
            raise HTTPException(
                status_code=400, 
                detail="user_id and keywords are required"
            )
        
        logger.info(f"Podcast generation request - User: {user_id}, Keywords: {keywords}")
        
        # Send task to Celery - specify task_worker queue
        task = state.celery_app.send_task(
            'tasks.generate_podcast',  # 正确的任务名称
            args=[user_id, keywords],
            queue='task_worker'  # 指定 task_worker 队列，而不是默认的 celery 队列
        )
        
        logger.info(f"Podcast task created with ID: {task.id}")
        
        return {
            "task_id": task.id,
            "status": "processing",
            "user_id": user_id,
            "keywords": keywords,
            "timestamp": datetime.now().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Podcast generation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Direct chat endpoint for testing
    Bypasses broker and directly triggers graph execution
    """
    try:
        if not state.celery_app:
            raise HTTPException(status_code=503, detail="Celery not initialized")
        
        # Trigger graph execution
        task = state.celery_app.send_task(
            'graph_worker.process_graph',
            args=[
                request.user_id,
                request.message,
                request.voice_response,
                request.lipsync,
                request.image_description,
                None,  # conversation_id (not used in direct chat endpoint)
                request.context or {}
            ],
            queue='graph_worker'  # Explicitly specify the graph_worker queue
        )
        
        return ChatResponse(
            execution_id=task.id,
            status="started",
            message="Graph execution started"
        )
        
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/chat/{execution_id}/stream")
async def stream_chat(execution_id: str):
    """
    Enhanced SSE endpoint with token streaming support
    """
    async def generate():
        """Generate streaming response with token-level events"""
        pubsub = state.redis_client.pubsub()
        
        # Subscribe to all relevant channels including token_stream
        channels = [
            f"graph:*:{execution_id}:token_stream",
            f"graph:*:{execution_id}:audio_stream",  # 新增音频流channel
            f"graph:*:{execution_id}:node_complete",
            f"graph:*:{execution_id}:complete",
            f"graph:*:{execution_id}:error"
        ]
        logger.info(f"📡 [SSE] Subscribing to Redis channels for execution_id: {execution_id}")
        for channel in channels:
            logger.info(f"    └─ {channel}")
        
        await pubsub.psubscribe(channels)
        
        # Audio timeout tracking
        complete_time = None
        audio_timeout = 15  # seconds
        audio_received_count = 0
        
        try:
            # Send initial connection event
            initial_event = {
                'type': 'stream_start',
                'execution_id': execution_id,
                'timestamp': datetime.now().isoformat()
            }
            yield f"data: {json.dumps(initial_event)}\n\n"
            
            # Stream events
            async for message in pubsub.listen():
                # Check for audio timeout if we're waiting for audio
                if complete_time is not None:
                    elapsed = asyncio.get_event_loop().time() - complete_time
                    if elapsed > audio_timeout:
                        logger.info(f"⏱️ [SSE] Audio timeout reached ({audio_timeout}s), ending stream")
                        break
                
                if message["type"] == "pmessage":
                    channel = message["channel"].decode('utf-8')
                    data = message["data"]
                    if isinstance(data, bytes):
                        data = data.decode()
                    
                    # Parse and handle different event types
                    try:
                        event_data = json.loads(data)
                        
                        # Handle token stream events
                        if 'token_stream' in channel:
                            token_metadata = event_data.get('metadata', {})
                            token_index = token_metadata.get('token_index', 0)
                            is_final = event_data.get('is_final', False)
                            
                            # Log significant token events
                            if is_final:
                                logger.info(f"🔚 [SSE] Received FINAL token for response_id: {event_data.get('response_id')}")
                            elif token_index % 10 == 1:  # Log every 10th token
                                logger.info(f"📨 [SSE] Token #{token_index} received on channel: {channel}")
                            
                            token_event = {
                                'type': 'token',
                                'content': event_data.get('token', ''),
                                'response_id': event_data.get('response_id'),
                                'is_final': is_final,
                                'metadata': token_metadata,
                                'timestamp': event_data.get('timestamp')
                            }
                            yield f"data: {json.dumps(token_event)}\n\n"
                        
                        # Handle node completion events
                        elif 'node_complete' in channel:
                            node_name = event_data.get('node')
                            node_output = event_data.get('node_output', {})
                            # Check if this node has streaming response
                            has_streaming = any(
                                key.startswith('response_') 
                                for key in node_output.keys()
                            )
                            logger.info(f"✅ [SSE] Node completed: {node_name}, has_streaming: {has_streaming}")
                            
                            node_event = {
                                'type': 'node_complete',
                                'node': node_name,
                                'has_streaming': has_streaming,
                                'timestamp': event_data.get('timestamp')
                            }
                            yield f"data: {json.dumps(node_event)}\n\n"
                        
                        # Handle audio stream events (新增)
                        elif 'audio_stream' in channel:
                            audio_received_count += 1
                            logger.info(f"🔊 [SSE] Audio segment #{event_data.get('sentence_index')} received, response_id: {event_data.get('response_id')}, total: {audio_received_count}")
                            audio_event = {
                                'type': 'audio',
                                'sentence_index': event_data.get('sentence_index'),
                                'audio_data': event_data.get('audio_data'),  # base64 encoded
                                'format': event_data.get('format', 'wav'),
                                'duration_ms': event_data.get('duration_ms'),
                                'response_id': event_data.get('response_id'),  # 重要：必须包含response_id
                                'timestamp': event_data.get('timestamp')
                            }
                            yield f"data: {json.dumps(audio_event)}\n\n"
                            
                            # Reset timeout when we receive audio
                            if complete_time is not None:
                                logger.info(f"📻 [SSE] Resetting audio timeout after receiving segment")
                                complete_time = asyncio.get_event_loop().time()
                        
                        # Handle execution complete
                        elif 'complete' in channel:
                            logger.info(f"🎉 [SSE] Execution completed for {execution_id}")
                            complete_event = {
                                'type': 'execution_complete',
                                'status': 'completed',
                                'timestamp': event_data.get('timestamp')
                            }
                            yield f"data: {json.dumps(complete_event)}\n\n"
                            
                            # Check if we need to wait for audio
                            # Get voice_response flag from Redis state
                            state_key = f"graph:{user_id}:{execution_id}"
                            graph_state = await state.redis_client.get(state_key)
                            if graph_state:
                                graph_data = json.loads(graph_state)
                                voice_response = graph_data.get('voice_response', False)
                                if voice_response:
                                    logger.info(f"📻 [SSE] Voice response enabled, waiting for audio (max 15s)...")
                                    # Set a flag to exit after timeout
                                    complete_time = asyncio.get_event_loop().time()
                                    audio_timeout = 15  # Wait max 15 seconds for audio
                                else:
                                    logger.info(f"🔇 [SSE] No voice response, ending stream")
                                    break
                            else:
                                logger.warning(f"Could not check voice_response, ending stream")
                                break
                        
                        # Handle errors
                        elif 'error' in channel:
                            logger.error(f"❌ [SSE] Execution error: {event_data.get('error')}")
                            error_event = {
                                'type': 'execution_error',
                                'error': event_data.get('error'),
                                'timestamp': event_data.get('timestamp')
                            }
                            yield f"data: {json.dumps(error_event)}\n\n"
                            break
                            
                    except json.JSONDecodeError:
                        logger.error(f"Failed to decode message: {data}")
                        
        finally:
            await pubsub.unsubscribe()
            await pubsub.close()
            
            # Send stream end event
            end_event = {
                'type': 'stream_end',
                'execution_id': execution_id,
                'timestamp': datetime.now().isoformat()
            }
            yield f"data: {json.dumps(end_event)}\n\n"
    
    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"  # Disable Nginx buffering
        }
    )


@app.get("/health")
async def health():
    """Health check endpoint"""
    checks = {
        "redis": False,
        "broker_registered": state.registered,
        "broker_connected": False,
        "celery": state.celery_app is not None
    }
    
    # Check Redis
    if state.redis_client:
        try:
            await state.redis_client.ping()
            checks["redis"] = True
        except:
            pass
    
    # Check WebSocket
    if state.broker_client and state.broker_client.ws:
        checks["broker_connected"] = not state.broker_client.ws.closed
    
    # Determine overall health
    is_healthy = checks["redis"] and checks["celery"]
    
    return {
        "status": "healthy" if is_healthy else "unhealthy",
        "timestamp": datetime.now().isoformat(),
        "checks": checks,
        "agent_id": AGENT_ID
    }


@app.get("/executions")
async def get_executions():
    """Get active executions (for debugging)"""
    return {
        "active_executions": state.active_executions,
        "count": len(state.active_executions)
    }


async def update_execution_stats_periodically():
    """Periodically update execution statistics in the WebSocket client"""
    while True:
        try:
            await asyncio.sleep(10)  # Update every 10 seconds
            
            if state.broker_client and state.broker_client.is_connected:
                # Update execution stats
                active_count = len(state.active_executions)
                total_count = active_count  # In v5, we track total differently
                
                # Update stats (for compatibility, still using the session_stats method name)
                state.broker_client.update_session_stats(active_count, total_count)
                
                # Send execution sync if needed
                if hasattr(state.broker_client, 'send_message'):
                    # Build execution data
                    real_executions = {}
                    for exec_id, info in state.active_executions.items():
                        real_executions[exec_id] = {
                            "execution_id": exec_id,
                            "user_id": info.get("user_id", "unknown"),
                            "started_at": info.get("started_at", datetime.now().isoformat())
                        }
                    
                    # Send execution sync
                    if real_executions:
                        sync_message = {
                            "type": "execution_sync",
                            "agent_id": AGENT_ID,
                            "active_executions": real_executions,
                            "execution_count": len(real_executions),
                            "timestamp": datetime.now().isoformat()
                        }
                        await state.broker_client.send_message(sync_message)
                        logger.debug(f"[EXECUTION-SYNC] Sent sync for {len(real_executions)} executions")
                        
        except Exception as e:
            logger.error(f"Error updating session stats: {e}")
            await asyncio.sleep(10)


# ===========================
# Main Entry Point
# ===========================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=API_HOST,
        port=API_PORT,
        reload=True,
        log_level="info"
    )
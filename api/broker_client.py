"""
Broker WebSocket Client for Gateway
与Broker的WebSocket连接客户端
"""

import asyncio
import json
import logging
from typing import Dict, Any, Optional, Callable
from datetime import datetime
from enum import Enum
import aiohttp
from aiohttp import ClientWebSocketResponse

logger = logging.getLogger(__name__)


class ConnectionState(Enum):
    """WebSocket connection states"""
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    RECONNECTING = "reconnecting"
    CLOSING = "closing"


class BrokerWebSocketClient:
    """
    Broker WebSocket客户端
    处理与Broker的WebSocket连接和消息路由
    """
    
    def __init__(self, 
                 broker_url: str,
                 agent_id: str,
                 on_message_callback: Optional[Callable] = None,
                 reconnect_interval: int = 5,
                 max_reconnect_attempts: int = -1):
        """
        初始化WebSocket客户端
        
        Args:
            broker_url: Broker WebSocket URL
            agent_id: Agent唯一标识
            on_message_callback: 消息处理回调函数
            reconnect_interval: 重连间隔(秒)
            max_reconnect_attempts: 最大重连次数 (-1 means infinite)
        """
        self.broker_url = broker_url
        self.agent_id = agent_id
        self.on_message_callback = on_message_callback
        self.reconnect_interval = reconnect_interval
        self.max_reconnect_attempts = max_reconnect_attempts
        
        self._state = ConnectionState.DISCONNECTED
        self.ws: Optional[ClientWebSocketResponse] = None
        self.session: Optional[aiohttp.ClientSession] = None
        self.running = False
        self.reconnect_attempts = 0
        
        # 心跳相关
        self.heartbeat_interval = 30  # 30秒发送一次health report
        self.heartbeat_task: Optional[asyncio.Task] = None
        
        # 消息队列（用于发送失败时缓存）
        self.message_queue: list[Dict[str, Any]] = []
        
        # Session statistics
        self._active_sessions = 0
        self._total_sessions = 0
        self._start_time = datetime.now()
        
        logger.info(f"BrokerWebSocketClient initialized for agent {agent_id}")
    
    async def connect(self) -> bool:
        """连接到Broker WebSocket"""
        try:
            if not self.session:
                self.session = aiohttp.ClientSession()
            
            logger.info(f"Connecting to broker WebSocket: {self.broker_url}")
            
            self.ws = await self.session.ws_connect(self.broker_url)
            self.running = True
            self.reconnect_attempts = 0
            
            logger.info(f"WebSocket connected successfully to {self.broker_url}")
            
            self._state = ConnectionState.CONNECTED
            
            # Send initial identification message
            await self.send_message({
                "type": "agent_connected",
                "agent_id": self.agent_id,
                "version": "1.0"
            })
            
            # 启动心跳 (health report loop)
            self.heartbeat_task = asyncio.create_task(self._heartbeat_loop())
            
            # 发送队列中的消息
            await self._flush_message_queue()
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to connect to broker WebSocket: {e}")
            return False
    
    async def disconnect(self):
        """断开WebSocket连接"""
        self.running = False
        
        if self.heartbeat_task:
            self.heartbeat_task.cancel()
            try:
                await self.heartbeat_task
            except asyncio.CancelledError:
                pass
            self.heartbeat_task = None
        
        if self.ws:
            await self.ws.close()
            self.ws = None
        
        if self.session:
            await self.session.close()
            self.session = None
        
        self._state = ConnectionState.DISCONNECTED
        logger.info("WebSocket disconnected")
    
    async def send_message(self, message: Dict[str, Any]) -> bool:
        """发送消息到Broker"""
        if not self.ws or self.ws.closed:
            logger.warning("WebSocket not connected, queuing message")
            self.message_queue.append(message)
            return False
        
        try:
            await self.ws.send_json(message)
            return True
        except Exception as e:
            logger.error(f"Failed to send message: {e}")
            self.message_queue.append(message)
            return False
    
    async def send_health_report(self, report_data: Dict[str, Any]):
        """发送健康报告"""
        message = {
            "type": "health_report",
            "agent_id": self.agent_id,
            "timestamp": datetime.now().isoformat(),
            "data": report_data
        }
        await self.send_message(message)
    
    async def send_event(self, event_type: str, event_data: Dict[str, Any]):
        """发送事件"""
        message = {
            "type": "event",
            "agent_id": self.agent_id,
            "event_type": event_type,
            "timestamp": datetime.now().isoformat(),
            "data": event_data
        }
        await self.send_message(message)
    
    async def _heartbeat_loop(self):
        """Send periodic health report messages"""
        while self.running and self.ws and not self.ws.closed:
            try:
                await asyncio.sleep(self.heartbeat_interval)
                if self.ws and not self.ws.closed:
                    # Calculate uptime
                    uptime_seconds = int((datetime.now() - self._start_time).total_seconds())
                    
                    # Send health report instead of simple heartbeat
                    health_report = {
                        "type": "health_report",
                        "agent_id": self.agent_id,
                        "uptime_seconds": uptime_seconds,
                        "active_sessions": self._active_sessions,
                        "total_sessions": self._total_sessions,
                        "memory_usage": self._get_memory_usage(),
                        "performance_metrics": self._get_performance_metrics(),
                        "timestamp": datetime.now().isoformat()
                    }
                    
                    await self.send_message(health_report)
                    logger.debug(f"Sent health report - uptime: {uptime_seconds}s")
                    
                    # Send session sync every 2 heartbeats (every ~1 minute by default)
                    if uptime_seconds % (self.heartbeat_interval * 2) < self.heartbeat_interval:
                        await self._send_session_sync()
                        
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in health report: {e}")
    
    async def _flush_message_queue(self):
        """发送队列中的消息"""
        while self.message_queue:
            message = self.message_queue.pop(0)
            success = await self.send_message(message)
            if not success:
                # 发送失败，重新加入队列
                self.message_queue.insert(0, message)
                break
    
    async def listen(self):
        """监听来自Broker的消息"""
        while self.running:
            try:
                if not self.ws or self.ws.closed:
                    logger.warning("WebSocket disconnected, attempting to reconnect...")
                    if self.max_reconnect_attempts > 0 and self.reconnect_attempts >= self.max_reconnect_attempts:
                        logger.error("Max reconnection attempts reached, stopping")
                        break
                    
                    self._state = ConnectionState.RECONNECTING
                    self.reconnect_attempts += 1
                    
                    # Calculate backoff delay (exponential backoff with max 60s)
                    delay = min(self.reconnect_interval * (2 ** (self.reconnect_attempts - 1)), 60)
                    logger.info(f"Reconnecting in {delay}s (attempt {self.reconnect_attempts})")
                    await asyncio.sleep(delay)
                    
                    if await self.connect():
                        logger.info("Reconnected successfully")
                    continue
                
                msg = await self.ws.receive()
                
                if msg.type == aiohttp.WSMsgType.TEXT:
                    data = json.loads(msg.data)
                    msg_type = data.get('type', 'unknown')
                    logger.info(f"[WS-CLIENT] Received message type: {msg_type}, full data: {data}")
                    
                    # Handle system messages
                    if msg_type == 'ping':
                        await self.send_message({"type": "pong"})
                        # If ping has a reason, handle it
                        reason = data.get('reason')
                        if reason == 'ttl_refresh':
                            logger.info("Received TTL refresh ping, sending immediate health report")
                            # Send an immediate health report
                            uptime_seconds = int((datetime.now() - self._start_time).total_seconds())
                            health_report = {
                                "type": "health_report",
                                "agent_id": self.agent_id,
                                "uptime_seconds": uptime_seconds,
                                "active_sessions": self._active_sessions,
                                "total_sessions": self._total_sessions,
                                "memory_usage": self._get_memory_usage(),
                                "performance_metrics": self._get_performance_metrics(),
                                "timestamp": datetime.now().isoformat()
                            }
                            await self.send_message(health_report)
                        continue
                    
                    # Handle health report acknowledgment
                    if msg_type == 'health_report_ack':
                        logger.debug("Health report acknowledged by broker")
                        continue
                    
                    # Call message callback for other messages
                    if self.on_message_callback:
                        await self.on_message_callback(data)
                        
                elif msg.type == aiohttp.WSMsgType.CLOSED:
                    logger.warning("WebSocket closed by server")
                    self.ws = None
                    
                elif msg.type == aiohttp.WSMsgType.ERROR:
                    logger.error(f"WebSocket error: {msg.data}")
                    self.ws = None
                    
            except Exception as e:
                logger.error(f"Error in listen loop: {e}")
                await asyncio.sleep(1)
        
        logger.info("Listen loop ended")
    
    async def start(self):
        """启动WebSocket客户端"""
        try:
            if await self.connect():
                await self.listen()
        finally:
            await self.disconnect()
    
    async def _send_session_sync(self) -> None:
        """Send session synchronization data to broker"""
        try:
            # This will be populated by main.py with real session data
            # For now, send basic sync message
            sync_message = {
                "type": "session_sync",
                "agent_id": self.agent_id,
                "real_active_sessions": {},
                "session_count": self._active_sessions,
                "timestamp": datetime.now().isoformat()
            }
            
            await self.send_message(sync_message)
            logger.info(f"[SESSION-SYNC] Sent sync for {self._active_sessions} sessions to broker")
            
        except Exception as e:
            logger.error(f"[SESSION-SYNC] Failed to send session sync: {e}")
    
    def _get_memory_usage(self) -> Dict[str, Any]:
        """Get current memory usage statistics"""
        # Placeholder - psutil not available
        return {}
    
    def _get_performance_metrics(self) -> Dict[str, Any]:
        """Get current performance metrics"""
        # Placeholder - psutil not available
        return {}
    
    def update_session_stats(self, active_sessions: int, total_sessions: int):
        """Update session statistics for health reports"""
        self._active_sessions = active_sessions
        self._total_sessions = total_sessions
    
    @property
    def is_connected(self) -> bool:
        """Check if currently connected"""
        return self._state == ConnectionState.CONNECTED and self.ws and not self.ws.closed
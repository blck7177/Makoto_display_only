"""
Graph States File System API Routes
Provides HTTP endpoints to read persisted graph states from file system
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional
from fastapi import APIRouter, HTTPException
from datetime import datetime
import os

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/graph-states", tags=["graph-states"])

# Configuration
GRAPH_STORAGE_DIR = Path(os.getenv("GRAPH_STORAGE_DIR", "./graph_states"))


@router.get("/users")
async def get_all_users():
    """Get list of all users from global index"""
    try:
        global_index_file = GRAPH_STORAGE_DIR / "global_index.json"
        
        if not global_index_file.exists():
            return {
                "users": [],
                "message": "No users found",
                "storage_path": str(GRAPH_STORAGE_DIR.absolute())
            }
        
        with open(global_index_file, 'r', encoding='utf-8') as f:
            global_index = json.load(f)
        
        # Get additional info for each user
        users_with_info = []
        for user_id in global_index.get("users", []):
            user_dir = GRAPH_STORAGE_DIR / user_id
            if user_dir.exists():
                # Try to get user info from index
                index_file = user_dir / "index.json"
                if index_file.exists():
                    with open(index_file, 'r', encoding='utf-8') as f:
                        user_index = json.load(f)
                        users_with_info.append({
                            "user_id": user_id,
                            "execution_count": user_index.get("total_count", 0),
                            "last_updated": user_index.get("last_updated", None)
                        })
                else:
                    users_with_info.append({
                        "user_id": user_id,
                        "execution_count": 0,
                        "last_updated": None
                    })
        
        return {
            "users": users_with_info,
            "total_users": len(users_with_info),
            "last_updated": global_index.get("last_updated"),
            "storage_path": str(GRAPH_STORAGE_DIR.absolute())
        }
        
    except Exception as e:
        logger.error(f"Error reading global index: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/users/{user_id}/executions")
async def get_user_executions(user_id: str):
    """Get execution history for a specific user"""
    try:
        user_dir = GRAPH_STORAGE_DIR / user_id
        index_file = user_dir / "index.json"
        
        if not index_file.exists():
            raise HTTPException(
                status_code=404, 
                detail=f"No executions found for user {user_id}"
            )
        
        with open(index_file, 'r', encoding='utf-8') as f:
            user_index = json.load(f)
        
        return {
            "user_id": user_id,
            "executions": user_index.get("executions", []),
            "total_count": user_index.get("total_count", 0),
            "last_updated": user_index.get("last_updated")
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error reading user executions: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/users/{user_id}/executions/{execution_id}")
async def get_execution_state(user_id: str, execution_id: str):
    """Get specific execution state data"""
    try:
        execution_file = GRAPH_STORAGE_DIR / user_id / f"{execution_id}.json"
        
        if not execution_file.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Execution {execution_id} not found for user {user_id}"
            )
        
        with open(execution_file, 'r', encoding='utf-8') as f:
            state_data = json.load(f)
        
        # Add file info
        file_stats = execution_file.stat()
        
        return {
            "user_id": user_id,
            "execution_id": execution_id,
            "state": state_data,
            "file_info": {
                "size_bytes": file_stats.st_size,
                "modified_time": datetime.fromtimestamp(file_stats.st_mtime).isoformat()
            }
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error reading execution state: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/users/{user_id}/latest")
async def get_latest_execution(user_id: str):
    """Get the latest execution state for a user"""
    try:
        latest_file = GRAPH_STORAGE_DIR / user_id / "latest.json"
        
        if not latest_file.exists():
            raise HTTPException(
                status_code=404,
                detail=f"No latest execution found for user {user_id}"
            )
        
        with open(latest_file, 'r', encoding='utf-8') as f:
            state_data = json.load(f)
        
        # Get execution_id from metadata
        execution_id = state_data.get("_metadata", {}).get("execution_id", "unknown")
        
        return {
            "user_id": user_id,
            "execution_id": execution_id,
            "state": state_data,
            "is_latest": True
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error reading latest execution: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/storage-info")
async def get_storage_info():
    """Get information about the storage directory"""
    try:
        if not GRAPH_STORAGE_DIR.exists():
            return {
                "exists": False,
                "path": str(GRAPH_STORAGE_DIR.absolute()),
                "message": "Storage directory does not exist"
            }
        
        # Count files and calculate total size
        total_files = 0
        total_size = 0
        user_count = 0
        
        for user_dir in GRAPH_STORAGE_DIR.iterdir():
            if user_dir.is_dir():
                user_count += 1
                for file in user_dir.iterdir():
                    if file.is_file() and file.suffix == '.json':
                        total_files += 1
                        total_size += file.stat().st_size
        
        return {
            "exists": True,
            "path": str(GRAPH_STORAGE_DIR.absolute()),
            "user_count": user_count,
            "total_files": total_files,
            "total_size_bytes": total_size,
            "total_size_mb": round(total_size / (1024 * 1024), 2)
        }
        
    except Exception as e:
        logger.error(f"Error getting storage info: {e}")
        raise HTTPException(status_code=500, detail=str(e))
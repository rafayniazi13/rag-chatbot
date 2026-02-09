"""
Memory Service - Manages conversation history per session.

Enables follow-up questions like:
User: "What is the attendance policy?"
Bot: "Students must maintain 75%..."
User: "What if I'm sick?" ← Uses conversation context
"""
import time
from typing import List, Dict, Optional
from collections import defaultdict
import threading


class ConversationMemory:
    """
    In-memory storage for conversation history.
    
    Stores last N messages per session_id.
    Automatically expires old sessions.
    """
    
    def __init__(self, max_messages_per_session: int = 10, session_timeout_minutes: int = 30):
        """
        Args:
            max_messages_per_session: Keep last N messages
            session_timeout_minutes: Clear session after this many minutes of inactivity
        """
        self.max_messages = max_messages_per_session
        self.session_timeout = session_timeout_minutes * 60  # Convert to seconds
        
        # Storage: {session_id: [(timestamp, role, content), ...]}
        self.conversations: Dict[str, List[tuple]] = defaultdict(list)
        
        # Last activity per session
        self.last_activity: Dict[str, float] = {}
        
        # Lock for thread safety
        self.lock = threading.Lock()
    
    def add_message(self, session_id: str, role: str, content: str):
        """
        Add a message to conversation history.
        
        Args:
            session_id: Unique session identifier
            role: 'user' or 'assistant'
            content: Message text
        """
        with self.lock:
            timestamp = time.time()
            
            # Add message
            self.conversations[session_id].append((timestamp, role, content))
            
            # Update last activity
            self.last_activity[session_id] = timestamp
            
            # Keep only last N messages
            if len(self.conversations[session_id]) > self.max_messages:
                self.conversations[session_id] = self.conversations[session_id][-self.max_messages:]
    
    def get_history(self, session_id: str, limit: Optional[int] = None) -> List[Dict[str, str]]:
        """
        Get conversation history for a session.
        
        Args:
            session_id: Session identifier
            limit: Max number of messages to return (None = all)
            
        Returns:
            List of messages: [{'role': 'user', 'content': '...'}, ...]
        """
        with self.lock:
            # Clean expired sessions first
            self._clean_expired_sessions()
            
            messages = self.conversations.get(session_id, [])
            
            # Apply limit
            if limit:
                messages = messages[-limit:]
            
            # Convert to dict format
            return [
                {'role': role, 'content': content}
                for _, role, content in messages
            ]
    
    def get_context_string(self, session_id: str, last_n: int = 3) -> str:
        """
        Get last N messages as a formatted string for LLM context.
        
        Args:
            session_id: Session identifier
            last_n: Number of recent messages to include
            
        Returns:
            Formatted string of recent conversation
        """
        history = self.get_history(session_id, limit=last_n)
        
        if not history:
            return ""
        
        context = "Recent conversation:\n"
        for msg in history:
            role_label = "User" if msg['role'] == 'user' else "Assistant"
            context += f"{role_label}: {msg['content']}\n"
        
        return context
    
    def clear_session(self, session_id: str):
        """Clear history for a specific session."""
        with self.lock:
            if session_id in self.conversations:
                del self.conversations[session_id]
            if session_id in self.last_activity:
                del self.last_activity[session_id]
    
    def _clean_expired_sessions(self):
        """Remove sessions that haven't been active recently."""
        current_time = time.time()
        expired_sessions = []
        
        for session_id, last_time in self.last_activity.items():
            if current_time - last_time > self.session_timeout:
                expired_sessions.append(session_id)
        
        for session_id in expired_sessions:
            del self.conversations[session_id]
            del self.last_activity[session_id]
    
    def get_active_sessions_count(self) -> int:
        """Return number of active sessions."""
        with self.lock:
            self._clean_expired_sessions()
            return len(self.conversations)
    
    def get_all_sessions(self) -> List[str]:
        """Return list of all active session IDs."""
        with self.lock:
            self._clean_expired_sessions()
            return list(self.conversations.keys())


# Global memory instance
conversation_memory = ConversationMemory(
    max_messages_per_session=10,
    session_timeout_minutes=30
)

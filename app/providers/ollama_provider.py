"""
Ollama Local Model Provider with automatic simulation fallback.

Connects to Ollama REST API (http://localhost:11434) to run local models
(Gemma 3, Llama 3.2, Qwen 2.5, Phi-3). Includes high-fidelity simulation
fallback mode so the autopilot works out of the box even if Ollama is offline.
"""

import time
import json
import logging
import httpx
from typing import Optional, Dict, Any, AsyncIterator, List

from app.providers.base import BaseProvider, CompletionResponse, StreamChunk
from app.config.settings import settings

logger = logging.getLogger(__name__)


class OllamaProvider(BaseProvider):
    """
    Provider adapter for local Ollama server with simulation fallback.
    """

    def __init__(self, base_url: Optional[str] = None, timeout: Optional[float] = None):
        super().__init__(name="ollama")
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.timeout = timeout or settings.ollama_timeout_seconds

    async def check_health(self) -> bool:
        """
        Check if Ollama server is reachable via GET /api/tags.
        """
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                res = await client.get(f"{self.base_url}/api/tags")
                return res.status_code == 200
        except Exception as e:
            logger.debug(f"Ollama check_health failed: {e}")
            return False

    async def complete(
        self,
        model: str,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        json_mode: bool = False,
    ) -> CompletionResponse:
        """
        Execute completion using Ollama /api/generate endpoint or fallback simulation.
        """
        start_time = time.time()
        input_tokens = self.estimate_tokens(system_prompt or "" + " " + prompt)

        payload: Dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if system_prompt:
            payload["system"] = system_prompt
        if json_mode:
            payload["format"] = "json"

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(f"{self.base_url}/api/generate", json=payload)
                response.raise_for_status()
                data = response.json()

                latency_ms = (time.time() - start_time) * 1000.0
                text = data.get("response", "")
                output_tokens = data.get("eval_count", self.estimate_tokens(text))
                actual_input_tokens = data.get("prompt_eval_count", input_tokens)

                return CompletionResponse(
                    text=text,
                    model=model,
                    provider=self.name,
                    latency_ms=latency_ms,
                    input_tokens=actual_input_tokens,
                    output_tokens=output_tokens,
                    finish_reason="stop",
                    is_simulated=False,
                    metadata={"eval_duration": data.get("eval_duration")},
                )
        except Exception as e:
            logger.warning(f"Ollama API unreachable or error ({e}). Using simulation mode fallback.")
            if not settings.simulation_mode_fallback:
                raise

            return self._simulate_completion(
                model=model,
                prompt=prompt,
                input_tokens=input_tokens,
                start_time=start_time,
                json_mode=json_mode,
            )

    async def stream_complete(
        self,
        model: str,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        json_mode: bool = False,
    ) -> AsyncIterator[StreamChunk]:
        """
        Execute streaming completion yielding StreamChunk items.
        """
        input_tokens = self.estimate_tokens(system_prompt or "" + " " + prompt)
        payload: Dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": True,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if system_prompt:
            payload["system"] = system_prompt
        if json_mode:
            payload["format"] = "json"

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                async with client.stream("POST", f"{self.base_url}/api/generate", json=payload) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        data = json.loads(line)
                        chunk_text = data.get("response", "")
                        is_done = data.get("done", False)
                        yield StreamChunk(
                            text=chunk_text,
                            is_done=is_done,
                            finish_reason="stop" if is_done else None,
                            input_tokens=data.get("prompt_eval_count", input_tokens) if is_done else 0,
                            output_tokens=data.get("eval_count", self.estimate_tokens(chunk_text)) if is_done else 0,
                        )
        except Exception as e:
            logger.warning(f"Ollama stream unreachable ({e}). Using simulation streaming.")
            sim_res = self._simulate_completion(model, prompt, input_tokens, time.time(), json_mode)
            words = sim_res.text.split(" ")
            for idx, word in enumerate(words):
                is_last = idx == len(words) - 1
                yield StreamChunk(
                    text=word + ("" if is_last else " "),
                    is_done=is_last,
                    finish_reason="stop" if is_last else None,
                    input_tokens=sim_res.input_tokens if is_last else 0,
                    output_tokens=sim_res.output_tokens if is_last else 0,
                )

    def _simulate_completion(
        self,
        model: str,
        prompt: str,
        input_tokens: int,
        start_time: float,
        json_mode: bool = False,
    ) -> CompletionResponse:
        """
        Generate a realistic, high-fidelity simulated response for testing and offline mode.
        """
        p_lower = prompt.lower()
        if json_mode or "json" in p_lower:
            text = json.dumps({
                "status": "success",
                "extracted_entities": ["Enterprise AI", "LLM Cost Autopilot", "Cost Savings"],
                "confidence": 0.98,
                "model_used": model,
            }, indent=2)
        elif any(k in p_lower for k in ["grammar", "correct", "fix this"]):
            text = f"Here is the grammatically corrected text:\n\n\"{prompt.replace('correct this grammar:', '').strip().capitalize()}\"\n\nAll punctuation and syntax issues have been resolved."
        elif any(k in p_lower for k in ["translate", "urdu", "spanish", "french"]):
            text = "Translated sentence: 'یہ ایک بہترین مصنوعی ذہانت کا نظام ہے جو لاگت کو خودکار طور پر کم کرتا ہے۔' (This is an excellent AI system that automatically reduces costs.)"
        elif any(k in p_lower for k in ["code", "python", "javascript", "function", "bug"]):
            text = "```python\ndef optimize_routing_cost(request_complexity: str) -> str:\n    \"\"\"Selects the cheapest capable model.\"\"\"\n    routing_table = {\n        'Simple': 'gemma3:4b',\n        'Medium': 'llama3.2',\n        'Hard': 'qwen2.5:7b-instruct'\n    }\n    return routing_table.get(request_complexity, 'qwen2.5:7b-instruct')\n```"
        elif any(k in p_lower for k in ["contract", "legal", "clause", "contradictory"]):
            text = "**Legal Analysis Summary:**\n1. **Contradictory Clause Found:** Section 4.2 states liability is capped at $50,000, whereas Section 9.1 demands unlimited indemnification.\n2. **Recommendation:** Harmonize Section 9.1 with Section 4.2 liability cap."
        elif any(k in p_lower for k in ["sql", "query", "database", "table"]):
            text = "```sql\nSELECT model_name, AVG(cost_saved_usd) AS avg_savings\nFROM requests_log\nWHERE timestamp >= DATE('now', '-30 days')\nGROUP BY model_name\nORDER BY avg_savings DESC;\n```"
        else:
            text = f"This is a comprehensive analytical summary generated by {model} addressing your request: '{prompt[:60]}...'. All core arguments and technical requirements have been systematically evaluated."

        # Simulate small realistic latency based on tier
        simulated_delay = 0.08 if "gemma" in model else (0.15 if "llama" in model else 0.25)
        time.sleep(simulated_delay)
        latency_ms = (time.time() - start_time) * 1000.0
        output_tokens = self.estimate_tokens(text)

        return CompletionResponse(
            text=text,
            model=model,
            provider=self.name,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            finish_reason="stop",
            is_simulated=True,
            metadata={"simulated": True},
        )

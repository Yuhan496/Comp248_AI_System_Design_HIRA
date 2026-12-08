import json
import requests
from groq import APIConnectionError, InternalServerError, RateLimitError
from config import OLLAMA_MODEL, get_groq_client

def _tool_calls(calls):
    result = []

    for call in calls or []:
        function = call.get("function", {}) if isinstance(call, dict) else call.function

        name = function.get("name", "") if isinstance(function, dict) else function.name
        args = function.get("arguments", {}) if isinstance(function, dict) else function.arguments

        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}

        result.append({
            "name": name,
            "arguments": args if isinstance(args, dict) else {}
        })

    return result


def ask_llm(messages, model, temperature=0, tools=None):

    client = get_groq_client()

    if client:
        try:
            options = {
                "model": model,
                "messages": messages,
                "temperature": temperature
            }

            if tools:
                options["tools"] = tools
                options["tool_choice"] = "auto"

            response = client.chat.completions.create(**options)
            message = response.choices[0].message

            return {
                "content": message.content or "",
                "tool_calls": _tool_calls(message.tool_calls)
            }

        except (APIConnectionError, InternalServerError, RateLimitError):
            pass

    data = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature}
    }

    if tools:
        data["tools"] = tools

    try:
        response = requests.post(
            "http://127.0.0.1:11434/api/chat",
            json=data,
            timeout=120
        )
        response.raise_for_status()

    except requests.RequestException as exc:
        raise RuntimeError(
            "Groq and Ollama are unavailable."
        ) from exc

    message = response.json().get("message", {})

    return {
        "content": message.get("content", ""),
        "tool_calls": _tool_calls(message.get("tool_calls"))
    }
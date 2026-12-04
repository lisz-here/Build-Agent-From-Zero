from __future__ import annotations

import ast
import math
import operator
from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain_core.tools import tool
from tavily import TavilyClient

from agents.memory import ShortTermMemory, format_deletion, normalize_domain


@dataclass
class SessionContext:
    user_id: str
    domain: str


def create_internet_search(api_key: str):
    client = TavilyClient(api_key=api_key)

    @tool
    def internet_search(
        query: str,
        max_results: int = 5,
        topic: Literal["general", "news", "finance"] = "general",
        include_raw_content: bool = False,
    ):
        """Search the internet for current or externally verifiable information."""
        return client.search(
            query,
            max_results=max(1, min(max_results, 10)),
            include_raw_content=include_raw_content,
            topic=topic,
        )

    return internet_search


@tool
def get_current_datetime(timezone_name: str = "Asia/Shanghai") -> str:
    """Get the current date and time in an IANA timezone.

    Use this tool whenever the user asks for the current date, time, weekday,
    or time in a specific region. Examples of valid timezone names include
    Asia/Shanghai, America/New_York, and Europe/London.
    """
    try:
        timezone = ZoneInfo(timezone_name)
    except ZoneInfoNotFoundError:
        return f"Unknown timezone: {timezone_name}"

    current_time = datetime.now(timezone)
    return current_time.strftime("%Y-%m-%d %H:%M:%S %A %Z (UTC%z)")


_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS = {
    "abs": abs,
    "ceil": math.ceil,
    "floor": math.floor,
    "round": round,
    "sqrt": math.sqrt,
}
_CONSTANTS = {"e": math.e, "pi": math.pi}


def _evaluate_expression(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _evaluate_expression(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in {int, float}:
        return node.value
    if isinstance(node, ast.Name) and node.id in _CONSTANTS:
        return _CONSTANTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate_expression(node.left)
        right = _evaluate_expression(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent is too large")
        return _BINARY_OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_evaluate_expression(node.operand))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCTIONS
        and not node.keywords
    ):
        return _FUNCTIONS[node.func.id](*[_evaluate_expression(arg) for arg in node.args])
    raise ValueError("unsupported expression")


@tool
def calculate(expression: str) -> str:
    """Safely evaluate arithmetic using +, -, *, /, //, %, ** and basic math functions."""
    if len(expression) > 500:
        return "Error: expression is too long"
    try:
        tree = ast.parse(expression, mode="eval")
        result = _evaluate_expression(tree)
        if not math.isfinite(float(result)):
            raise ValueError("result is not finite")
        return str(result)
    except (ArithmeticError, SyntaxError, TypeError, ValueError) as exc:
        return f"Error: {exc}"


def create_memory_tools(memory: ShortTermMemory, context: SessionContext):
    @tool
    def remember(content: str, domain: str = "") -> str:
        """Save a useful fact or decision in expiring short-term memory."""
        target_domain = normalize_domain(domain) or normalize_domain(context.domain)
        item = memory.remember(context.user_id, target_domain, content)
        return f"Remembered in domain '{target_domain}' with id {item.id}."

    @tool
    def recall_memory(query: str = "", domain: str = "*", limit: int = 6) -> str:
        """Recall short-term memories. Use domain='*' to search across domains."""
        selected_domain = (
            None if domain.strip() in {"", "*"} else normalize_domain(domain)
        )
        items = memory.recall(
            context.user_id,
            query,
            domain=selected_domain,
            preferred_domain=context.domain,
            limit=max(1, min(limit, 20)),
        )
        if not items:
            return "No matching short-term memories."
        return "\n".join(
            f"- [{item.domain}] {item.content} (id={item.id})" for item in items
        )

    @tool
    def forget_memory(domain: str = "current") -> str:
        """Delete memories for the current domain, one named domain, or all."""
        normalized = domain.strip().casefold()
        if normalized in {"*", "all"}:
            selected_domain = None
        elif normalized in {"", "current"}:
            selected_domain = normalize_domain(context.domain)
        else:
            # A concrete domain name means exactly that partition, not the
            # current one. Silently redirecting here used to make the tool
            # report a scope it had not deleted.
            selected_domain = normalize_domain(domain)
        deleted = memory.forget(context.user_id, selected_domain)
        return format_deletion(deleted, selected_domain)

    return [remember, recall_memory, forget_memory]

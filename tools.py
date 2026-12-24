"""Инструменты агента: калькулятор, дата/время и RAG-поиск."""
import ast
import logging
import operator
from datetime import datetime

from langchain_core.tools import tool

import rag

logger = logging.getLogger("agent.tools")

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.USub: operator.neg, ast.UAdd: operator.pos}

_WEEKDAYS_RU = ["Понедельник", "Вторник", "Среда", "Четверг", "Пятница", "Суббота", "Воскресенье"]


def _log_call(name: str, tool_input, result: str) -> None:
    short_result = result if len(result) <= 200 else result[:200] + "..."
    logger.info("TOOL_CALL tool=%s input=%s -> %s", name, tool_input, short_result)


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("слишком большая степень")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ValueError("деление на ноль")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("недопустимое выражение")


@tool
def calculator(expression: str) -> str:
    """Вычисляет арифметическое выражение: числа, + - * / // % ** и скобки."""
    try:
        if len(expression) > 200:
            raise ValueError("слишком длинное выражение")
        value = _eval_node(ast.parse(expression, mode="eval"))
        result = str(value)
    except Exception as exc:
        result = f"Ошибка вычисления: {exc}"
    _log_call("calculator", expression, result)
    return result


@tool
def get_current_datetime() -> str:
    """Возвращает текущие дату, время и день недели."""
    now = datetime.now()
    day = _WEEKDAYS_RU[now.weekday()]
    result = f"{day}, {now.strftime('%d.%m.%Y %H:%M')}"
    _log_call("get_current_datetime", "", result)
    return result


@tool
def rag_search(query: str) -> str:
    """Ищет ответ на вопрос в локальных документах (RAG по папке docs)."""
    result = rag.search(query, k=3)
    _log_call("rag_search", query, result)
    return result

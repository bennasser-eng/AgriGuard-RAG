import ast, operator, re

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}
EXPR = re.compile(r"[\d\s\.,\+\-\*/\(\)x×]+")

def _eval(node):
    if isinstance(node, ast.Expression): return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)): return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPS: return OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPS: return OPS[type(node.op)](_eval(node.operand))
    raise ValueError("opération non autorisée")

class CalculatorTool:
    name = "calculator"
    def matches(self, query: str) -> bool:
        return bool(re.search(r"\d\s*[\+\-\*/x×]\s*\d", query))
    def run(self, query: str) -> str:
        expr = max(EXPR.findall(query.replace(",", ".")), key=len).strip().replace("x", "*").replace("×", "*")
        result = _eval(ast.parse(expr, mode="eval"))
        return f"Calcul : {expr} = {result:g}"
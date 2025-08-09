import asyncio
import json
import traceback
from typing import Any, Dict, List, Union
import numpy as np
import autograd.numpy as anp
from autograd import grad, jacobian, hessian
import sympy as sp
from sympy import symbols, diff, sympify, latex

from mcp.server.models import InitializationOptions
import mcp.types as types
from mcp.server import NotificationOptions, Server
from pydantic import AnyUrl
import mcp.server.stdio

# Store function definitions and their derivatives for caching
function_cache: Dict[str, Dict[str, Any]] = {}

server = Server("differentiation-server")

@server.list_tools()
async def handle_list_tools() -> list[types.Tool]:
    """
    List available differentiation tools.
    """
    return [
        types.Tool(
            name="differentiate_symbolic",
            description="Compute symbolic derivatives of mathematical expressions using SymPy",
            inputSchema={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Mathematical expression to differentiate (e.g., 'x**2 + 3*x + 1')"
                    },
                    "variable": {
                        "type": "string",
                        "description": "Variable to differentiate with respect to (e.g., 'x')",
                        "default": "x"
                    },
                    "order": {
                        "type": "integer",
                        "description": "Order of derivative (1 for first derivative, 2 for second, etc.)",
                        "default": 1,
                        "minimum": 1,
                        "maximum": 10
                    },
                    "simplify": {
                        "type": "boolean",
                        "description": "Whether to simplify the result",
                        "default": True
                    }
                },
                "required": ["expression"]
            },
        ),
        types.Tool(
            name="differentiate_numerical",
            description="Compute numerical derivatives using autograd for specific function values",
            inputSchema={
                "type": "object",
                "properties": {
                    "function_def": {
                        "type": "string",
                        "description": "Python function definition using autograd.numpy (e.g., 'lambda x: anp.sin(x) + x**2')"
                    },
                    "point": {
                        "type": "number",
                        "description": "Point at which to evaluate the derivative"
                    },
                    "order": {
                        "type": "integer",
                        "description": "Order of derivative (1 for gradient, 2 for Hessian)",
                        "default": 1,
                        "minimum": 1,
                        "maximum": 2
                    }
                },
                "required": ["function_def", "point"]
            },
        ),
        types.Tool(
            name="partial_derivatives",
            description="Compute partial derivatives for multivariable functions",
            inputSchema={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Multivariable expression (e.g., 'x**2 + y**2 + x*y')"
                    },
                    "variables": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of variables (e.g., ['x', 'y'])",
                        "default": ["x", "y"]
                    },
                    "mixed_order": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Order of partial derivative for each variable (e.g., [1, 1] for ∂²f/∂x∂y)",
                        "default": [1]
                    }
                },
                "required": ["expression"]
            },
        ),
        types.Tool(
            name="gradient_vector",
            description="Compute the gradient vector of a multivariable function",
            inputSchema={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Multivariable expression"
                    },
                    "variables": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of variables",
                        "default": ["x", "y"]
                    },
                    "point": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "Point at which to evaluate gradient (optional for symbolic)"
                    }
                },
                "required": ["expression"]
            },
        ),
        types.Tool(
            name="chain_rule",
            description="Apply the chain rule for composite functions",
            inputSchema={
                "type": "object",
                "properties": {
                    "outer_function": {
                        "type": "string",
                        "description": "Outer function (e.g., 'sin(u)' where u is the inner function)"
                    },
                    "inner_function": {
                        "type": "string",
                        "description": "Inner function (e.g., 'x**2 + 1')"
                    },
                    "variable": {
                        "type": "string",
                        "description": "Variable to differentiate with respect to",
                        "default": "x"
                    },
                    "inner_var": {
                        "type": "string",
                        "description": "Variable name for inner function in outer function",
                        "default": "u"
                    }
                },
                "required": ["outer_function", "inner_function"]
            },
        ),
        types.Tool(
            name="implicit_differentiation",
            description="Perform implicit differentiation for equations of the form F(x,y) = 0",
            inputSchema={
                "type": "object",
                "properties": {
                    "equation": {
                        "type": "string",
                        "description": "Implicit equation (e.g., 'x**2 + y**2 - 1' for x² + y² = 1)"
                    },
                    "dependent_var": {
                        "type": "string",
                        "description": "Dependent variable (usually 'y')",
                        "default": "y"
                    },
                    "independent_var": {
                        "type": "string",
                        "description": "Independent variable (usually 'x')",
                        "default": "x"
                    }
                },
                "required": ["equation"]
            },
        )
    ]

@server.call_tool()
async def handle_call_tool(
    name: str, arguments: dict | None
) -> list[types.TextContent | types.ImageContent | types.EmbeddedResource]:
    """
    Handle differentiation tool execution requests.
    """
    if not arguments:
        raise ValueError("Missing arguments")

    try:
        if name == "differentiate_symbolic":
            return await handle_symbolic_differentiation(arguments)
        elif name == "differentiate_numerical":
            return await handle_numerical_differentiation(arguments)
        elif name == "partial_derivatives":
            return await handle_partial_derivatives(arguments)
        elif name == "gradient_vector":
            return await handle_gradient_vector(arguments)
        elif name == "chain_rule":
            return await handle_chain_rule(arguments)
        elif name == "implicit_differentiation":
            return await handle_implicit_differentiation(arguments)
        else:
            raise ValueError(f"Unknown tool: {name}")
    except Exception as e:
        return [
            types.TextContent(
                type="text",
                text=f"Error: {str(e)}\n\nTraceback:\n{traceback.format_exc()}",
            )
        ]

async def handle_symbolic_differentiation(arguments: dict) -> list[types.TextContent]:
    """Handle symbolic differentiation using SymPy"""
    expression_str = arguments.get("expression")
    variable_str = arguments.get("variable", "x")
    order = arguments.get("order", 1)
    should_simplify = arguments.get("simplify", True)
    
    # Parse the expression and variable
    var = symbols(variable_str)
    expr = sympify(expression_str)
    
    # Compute the derivative
    derivative = expr
    for _ in range(order):
        derivative = diff(derivative, var)
    
    if should_simplify:
        derivative = sp.simplify(derivative)
    
    # Format the result
    result_text = f"**Symbolic Differentiation**\n\n"
    result_text += f"Original expression: {expr}\n"
    result_text += f"Variable: {variable_str}\n"
    result_text += f"Order: {order}\n\n"
    result_text += f"Derivative: {derivative}\n\n"
    result_text += f"LaTeX: ${latex(derivative)}$\n"
    
    return [types.TextContent(type="text", text=result_text)]

async def handle_numerical_differentiation(arguments: dict) -> list[types.TextContent]:
    """Handle numerical differentiation using autograd"""
    function_def_str = arguments.get("function_def")
    point = arguments.get("point")
    order = arguments.get("order", 1)
    
    # Create a safe namespace for evaluation
    namespace = {"anp": anp, "np": np}
    
    # Evaluate the function definition
    func = eval(function_def_str, namespace)
    
    # Compute derivatives
    if order == 1:
        grad_func = grad(func)
        derivative_value = grad_func(point)
        result_text = f"**Numerical Differentiation (First Order)**\n\n"
        result_text += f"Function: {function_def_str}\n"
        result_text += f"Point: {point}\n\n"
        result_text += f"Derivative at x = {point}: {derivative_value}\n"
    elif order == 2:
        hess_func = hessian(func)
        derivative_value = hess_func(point)
        result_text = f"**Numerical Differentiation (Second Order)**\n\n"
        result_text += f"Function: {function_def_str}\n"
        result_text += f"Point: {point}\n\n"
        result_text += f"Second derivative at x = {point}: {derivative_value}\n"
    
    return [types.TextContent(type="text", text=result_text)]

async def handle_partial_derivatives(arguments: dict) -> list[types.TextContent]:
    """Handle partial derivatives computation"""
    expression_str = arguments.get("expression")
    variables_list = arguments.get("variables", ["x", "y"])
    mixed_order = arguments.get("mixed_order", [1])
    
    # Parse variables and expression
    vars_symbols = [symbols(var) for var in variables_list]
    expr = sympify(expression_str)
    
    result_text = f"**Partial Derivatives**\n\n"
    result_text += f"Expression: {expr}\n"
    result_text += f"Variables: {variables_list}\n\n"
    
    # Compute partial derivatives
    if len(mixed_order) == 1:
        # First-order partials for all variables
        order = mixed_order[0]
        for i, var in enumerate(vars_symbols):
            partial = expr
            for _ in range(order):
                partial = diff(partial, var)
            result_text += f"∂^{order}f/∂{variables_list[i]}^{order} = {partial}\n"
            result_text += f"LaTeX: ${latex(partial)}$\n\n"
    else:
        # Mixed partial derivatives
        partial = expr
        derivative_notation = "∂^" + str(sum(mixed_order)) + "f/"
        for i, (var, order) in enumerate(zip(vars_symbols, mixed_order)):
            for _ in range(order):
                partial = diff(partial, var)
            if order > 1:
                derivative_notation += f"∂{variables_list[i]}^{order}"
            else:
                derivative_notation += f"∂{variables_list[i]}"
        
        result_text += f"{derivative_notation} = {partial}\n"
        result_text += f"LaTeX: ${latex(partial)}$\n"
    
    return [types.TextContent(type="text", text=result_text)]

async def handle_gradient_vector(arguments: dict) -> list[types.TextContent]:
    """Handle gradient vector computation"""
    expression_str = arguments.get("expression")
    variables_list = arguments.get("variables", ["x", "y"])
    point = arguments.get("point")
    
    # Parse variables and expression
    vars_symbols = [symbols(var) for var in variables_list]
    expr = sympify(expression_str)
    
    # Compute gradient
    gradient = [diff(expr, var) for var in vars_symbols]
    
    result_text = f"**Gradient Vector**\n\n"
    result_text += f"Function: f({', '.join(variables_list)}) = {expr}\n\n"
    result_text += f"Gradient: ∇f = ("
    result_text += ", ".join([str(g) for g in gradient])
    result_text += ")\n\n"
    
    # Component-wise display
    for i, (var, grad_component) in enumerate(zip(variables_list, gradient)):
        result_text += f"∂f/∂{var} = {grad_component}\n"
    
    # Evaluate at point if provided
    if point and len(point) == len(variables_list):
        result_text += f"\n**Evaluated at point {point}:**\n"
        substitutions = {var: val for var, val in zip(vars_symbols, point)}
        gradient_at_point = [float(g.subs(substitutions)) for g in gradient]
        result_text += f"∇f{tuple(point)} = {gradient_at_point}\n"
    
    result_text += f"\n**LaTeX:** ∇f = $\\begin{{pmatrix}} {' \\\\\\\\ '.join([latex(g) for g in gradient])} \\end{{pmatrix}}$"
    
    return [types.TextContent(type="text", text=result_text)]

async def handle_chain_rule(arguments: dict) -> list[types.TextContent]:
    """Handle chain rule application"""
    outer_func_str = arguments.get("outer_function")
    inner_func_str = arguments.get("inner_function")
    variable_str = arguments.get("variable", "x")
    inner_var_str = arguments.get("inner_var", "u")
    
    # Parse expressions
    x = symbols(variable_str)
    u = symbols(inner_var_str)
    
    outer_func = sympify(outer_func_str)
    inner_func = sympify(inner_func_str)
    
    # Compute derivatives
    outer_derivative = diff(outer_func, u)
    inner_derivative = diff(inner_func, x)
    
    # Apply chain rule: substitute inner function into outer derivative
    outer_derivative_substituted = outer_derivative.subs(u, inner_func)
    chain_rule_result = outer_derivative_substituted * inner_derivative
    chain_rule_simplified = sp.simplify(chain_rule_result)
    
    result_text = f"**Chain Rule Application**\n\n"
    result_text += f"Outer function: f({inner_var_str}) = {outer_func}\n"
    result_text += f"Inner function: {inner_var_str}({variable_str}) = {inner_func}\n\n"
    result_text += f"Composite function: f({inner_func}) = {outer_func.subs(u, inner_func)}\n\n"
    result_text += f"**Step by step:**\n"
    result_text += f"1. df/d{inner_var_str} = {outer_derivative}\n"
    result_text += f"2. d{inner_var_str}/d{variable_str} = {inner_derivative}\n"
    result_text += f"3. By chain rule: df/d{variable_str} = (df/d{inner_var_str}) × (d{inner_var_str}/d{variable_str})\n\n"
    result_text += f"**Result:** df/d{variable_str} = {chain_rule_simplified}\n\n"
    result_text += f"**LaTeX:** $\\frac{{df}}{{d{variable_str}}} = {latex(chain_rule_simplified)}$"
    
    return [types.TextContent(type="text", text=result_text)]

async def handle_implicit_differentiation(arguments: dict) -> list[types.TextContent]:
    """Handle implicit differentiation"""
    equation_str = arguments.get("equation")
    dependent_var_str = arguments.get("dependent_var", "y")
    independent_var_str = arguments.get("independent_var", "x")
    
    # Parse variables and equation
    x = symbols(independent_var_str)
    y = symbols(dependent_var_str)
    
    # Parse the equation (assuming it equals 0)
    equation = sympify(equation_str)
    
    # Perform implicit differentiation
    # F(x,y) = 0, so dF/dx + (dF/dy)(dy/dx) = 0
    # Therefore: dy/dx = -(dF/dx)/(dF/dy)
    
    dF_dx = diff(equation, x)
    dF_dy = diff(equation, y)
    
    if dF_dy == 0:
        result_text = f"**Error:** Cannot perform implicit differentiation - ∂F/∂{dependent_var_str} = 0"
        return [types.TextContent(type="text", text=result_text)]
    
    dy_dx = sp.simplify(-dF_dx / dF_dy)
    
    result_text = f"**Implicit Differentiation**\n\n"
    result_text += f"Equation: {equation} = 0\n\n"
    result_text += f"**Step by step:**\n"
    result_text += f"1. Differentiate both sides with respect to {independent_var_str}\n"
    result_text += f"2. ∂F/∂{independent_var_str} = {dF_dx}\n"
    result_text += f"3. ∂F/∂{dependent_var_str} = {dF_dy}\n"
    result_text += f"4. By implicit differentiation: d{dependent_var_str}/d{independent_var_str} = -(∂F/∂{independent_var_str})/(∂F/∂{dependent_var_str})\n\n"
    result_text += f"**Result:** d{dependent_var_str}/d{independent_var_str} = {dy_dx}\n\n"
    result_text += f"**LaTeX:** $\\frac{{d{dependent_var_str}}}{{d{independent_var_str}}} = {latex(dy_dx)}$"
    
    return [types.TextContent(type="text", text=result_text)]

@server.list_prompts()
async def handle_list_prompts() -> list[types.Prompt]:
    """
    List available prompts for differentiation assistance.
    """
    return [
        types.Prompt(
            name="differentiation-help",
            description="Get help with differentiation concepts and choose the right tool",
            arguments=[
                types.PromptArgument(
                    name="topic",
                    description="Specific differentiation topic (basic, chain-rule, implicit, partial, etc.)",
                    required=False,
                )
            ],
        ),
        types.Prompt(
            name="calculus-problem-solver",
            description="Structured approach to solving calculus problems involving differentiation",
            arguments=[
                types.PromptArgument(
                    name="problem",
                    description="The calculus problem you need to solve",
                    required=True,
                ),
                types.PromptArgument(
                    name="approach",
                    description="Preferred approach: symbolic, numerical, or both",
                    required=False,
                )
            ],
        )
    ]

@server.get_prompt()
async def handle_get_prompt(
    name: str, arguments: dict[str, str] | None
) -> types.GetPromptResult:
    """
    Generate differentiation-related prompts.
    """
    if name == "differentiation-help":
        topic = (arguments or {}).get("topic", "general")
        
        help_content = f"""# Differentiation Help - {topic.title()}

## Available Tools:
1. **differentiate_symbolic** - For exact symbolic derivatives using SymPy
2. **differentiate_numerical** - For numerical derivatives using autograd
3. **partial_derivatives** - For multivariable functions
4. **gradient_vector** - For gradient computation
5. **chain_rule** - For composite functions
6. **implicit_differentiation** - For implicit equations

## When to use each tool:
- Use **symbolic** for exact mathematical expressions
- Use **numerical** when you have a specific function and point
- Use **partial** for functions of multiple variables
- Use **gradient** for optimization problems
- Use **chain_rule** for composite functions like f(g(x))
- Use **implicit** for equations like x² + y² = 1

What would you like to differentiate?"""

        return types.GetPromptResult(
            description=f"Differentiation help for {topic}",
            messages=[
                types.PromptMessage(
                    role="user",
                    content=types.TextContent(type="text", text=help_content),
                )
            ],
        )
    
    elif name == "calculus-problem-solver":
        problem = (arguments or {}).get("problem", "")
        approach = (arguments or {}).get("approach", "symbolic")
        
        solver_content = f"""# Calculus Problem Solver

**Problem:** {problem}
**Preferred Approach:** {approach}

## Problem Analysis:
Let me help you solve this step by step.

1. **Identify the type of differentiation needed:**
   - Single variable derivative
   - Partial derivatives
   - Chain rule application
   - Implicit differentiation

2. **Choose the appropriate tool:**
   - For symbolic solutions: use differentiate_symbolic
   - For numerical evaluation: use differentiate_numerical
   - For multiple variables: use partial_derivatives or gradient_vector
   - For composite functions: use chain_rule
   - For implicit equations: use implicit_differentiation

3. **Apply the tool with proper parameters**

4. **Interpret the results**

What specific aspects of this problem would you like me to help with?"""

        return types.GetPromptResult(
            description="Calculus problem solving assistance",
            messages=[
                types.PromptMessage(
                    role="user",
                    content=types.TextContent(type="text", text=solver_content),
                )
            ],
        )
    
    else:
        raise ValueError(f"Unknown prompt: {name}")

async def main():
    # Run the server using stdin/stdout streams
    async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            InitializationOptions(
                server_name="differentiation-server",
                server_version="1.0.0",
                capabilities=server.get_capabilities(
                    notification_options=NotificationOptions(),
                    experimental_capabilities={},
                ),
            ),
        )
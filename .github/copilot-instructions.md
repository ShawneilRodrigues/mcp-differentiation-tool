# Copilot Instructions for Differentiation MCP Server

<!-- Use this file to provide workspace-specific custom instructions to Copilot. For more details, visit https://code.visualstudio.com/docs/copilot/copilot-customization#_use-a-githubcopilotinstructionsmd-file -->

## Project Overview

This is an MCP (Model Context Protocol) server that provides mathematical differentiation capabilities using both symbolic computation (SymPy) and automatic differentiation (autograd).

## Key Guidelines

1. **MCP Server Development**: You can find more info and examples at https://modelcontextprotocol.io/llms-full.txt

2. **Mathematical Libraries**:
   - Use `sympy` for symbolic mathematics and exact derivatives
   - Use `autograd.numpy` (imported as `anp`) for numerical differentiation
   - Use `numpy` for general array operations

3. **Code Style**:
   - Follow async/await patterns for all MCP server handlers
   - Use proper error handling with try/catch blocks
   - Return detailed, formatted responses with mathematical notation
   - Include LaTeX formatting for mathematical expressions

4. **Differentiation Tools**:
   - `differentiate_symbolic`: For exact symbolic derivatives
   - `differentiate_numerical`: For numerical evaluation at specific points
   - `partial_derivatives`: For multivariable functions
   - `gradient_vector`: For gradient computation
   - `chain_rule`: For composite functions
   - `implicit_differentiation`: For implicit equations

5. **Function Definitions**:
   - When working with autograd, use `anp` (autograd.numpy) instead of `np`
   - For symbolic expressions, use SymPy's `sympify` to parse strings
   - Always validate inputs and provide meaningful error messages

6. **Response Formatting**:
   - Use markdown formatting for tool responses
   - Include step-by-step explanations for complex operations
   - Provide both human-readable and LaTeX representations
   - Show intermediate steps for educational value

## Dependencies

- `mcp`: Model Context Protocol framework
- `autograd`: Automatic differentiation
- `sympy`: Symbolic mathematics
- `numpy`: Numerical operations

## Testing

When testing differentiation functionality:
- Test with simple polynomials first (e.g., `x**2 + 3*x + 1`)
- Verify with transcendental functions (e.g., `sin(x)`, `exp(x)`)
- Test multivariable functions for partial derivatives
- Check chain rule with composite functions
- Validate implicit differentiation with standard equations

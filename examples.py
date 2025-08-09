#!/usr/bin/env python3
"""
Example script demonstrating the Differentiation MCP Server functionality.
This script shows how the various differentiation tools work.
"""

import asyncio
import sys
import os

# Add the src directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from differentiation_server.server import (
    handle_symbolic_differentiation,
    handle_numerical_differentiation,
    handle_partial_derivatives,
    handle_gradient_vector,
    handle_chain_rule,
    handle_implicit_differentiation
)

async def run_examples():
    """Run example differentiation calculations."""
    
    print("🧮 Differentiation MCP Server Examples\n")
    print("=" * 50)
    
    # Example 1: Symbolic Differentiation
    print("\n1. SYMBOLIC DIFFERENTIATION")
    print("-" * 30)
    result = await handle_symbolic_differentiation({
        "expression": "x**3 + 2*x**2 + 3*x + 1",
        "variable": "x",
        "order": 1,
        "simplify": True
    })
    print(result[0].text)
    
    # Example 2: Numerical Differentiation
    print("\n2. NUMERICAL DIFFERENTIATION")
    print("-" * 30)
    result = await handle_numerical_differentiation({
        "function_def": "lambda x: anp.sin(x) + x**2",
        "point": 1.0,
        "order": 1
    })
    print(result[0].text)
    
    # Example 3: Partial Derivatives
    print("\n3. PARTIAL DERIVATIVES")
    print("-" * 30)
    result = await handle_partial_derivatives({
        "expression": "x**2 + y**2 + x*y",
        "variables": ["x", "y"]
    })
    print(result[0].text)
    
    # Example 4: Gradient Vector
    print("\n4. GRADIENT VECTOR")
    print("-" * 30)
    result = await handle_gradient_vector({
        "expression": "x**2 + 2*y**2",
        "variables": ["x", "y"],
        "point": [1, 2]
    })
    print(result[0].text)
    
    # Example 5: Chain Rule
    print("\n5. CHAIN RULE")
    print("-" * 30)
    result = await handle_chain_rule({
        "outer_function": "sin(u)",
        "inner_function": "x**2 + 1",
        "variable": "x"
    })
    print(result[0].text)
    
    # Example 6: Implicit Differentiation
    print("\n6. IMPLICIT DIFFERENTIATION")
    print("-" * 30)
    result = await handle_implicit_differentiation({
        "equation": "x**2 + y**2 - 1",
        "dependent_var": "y",
        "independent_var": "x"
    })
    print(result[0].text)
    
    print("\n" + "=" * 50)
    print("✅ All examples completed successfully!")
    print("🚀 Your Differentiation MCP Server is ready to use!")

if __name__ == "__main__":
    asyncio.run(run_examples())

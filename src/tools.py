import datetime
import wikipedia
import ast
import operator
import re

class AgentTools:
    """
    Deterministic tools for the MiniMind Agent.
    These are executed locally by Python to ensure the LLM does not hallucinate
    math, dates, or external knowledge facts.
    """

    @staticmethod
    def get_tool_descriptions() -> str:
        """Returns the formatted description of tools for the ReAct Prompt."""
        return """
        1. Calculator: Use this to perform math. Input MUST be a valid mathematical expression (e.g. 234 * 567).
        2. Calendar: Use this to get the current date, time, and day of the week. Input can be empty.
        3. Wikipedia: Use this to search general knowledge only if the answer is not in the document. Input MUST be a search query string.
        """

    @staticmethod
    def execute_tool(tool_name: str, tool_input: str) -> str:
        """Routes the LLM's requested action to the actual Python function."""
        tool_name = tool_name.strip().lower()
        
        try:
            if "calculator" in tool_name:
                return AgentTools._run_calculator(tool_input)
            elif "calendar" in tool_name:
                return AgentTools._run_calendar()
            elif "wikipedia" in tool_name:
                return AgentTools._run_wikipedia(tool_input)
            else:
                return f"Error: Tool '{tool_name}' not found. Available tools: Calculator, Calendar, Wikipedia."
        except Exception as e:
            return f"Error executing {tool_name}: {str(e)}"

    @staticmethod
    def _run_calculator(expression: str) -> str:
        """
        Safely evaluates mathematical strings using AST. 
        Supported operators: +, -, *, /, ^ (handled as **).
        """
        # Cleanup string
        expression = expression.replace('^', '**')
        # Remove anything that isn't a number or basic operator
        expression = re.sub(r'[^0-9\+\-\*\/\(\)\.\s]', '', expression)
        
        if not expression.strip():
            return "Error: Invalid math expression."

        # Define supported AST node operators safely
        operators = {
            ast.Add: operator.add, ast.Sub: operator.sub,
            ast.Mult: operator.mul, ast.Div: operator.truediv,
            ast.Pow: operator.pow, ast.BitXor: operator.xor,
            ast.USub: operator.neg
        }

        def eval_node(node):
            if isinstance(node, ast.Num): # <number>
                return node.n
            elif isinstance(node, ast.BinOp): # <left> <operator> <right>
                return operators[type(node.op)](eval_node(node.left), eval_node(node.right))
            elif isinstance(node, ast.UnaryOp): # <operator> <operand> e.g., -1
                return operators[type(node.op)](eval_node(node.operand))
            else:
                raise TypeError(node)
                
        try:
            tree = ast.parse(expression, mode='eval').body
            result = eval_node(tree)
            # Format nicely
            if isinstance(result, float) and result.is_integer():
                result = int(result)
            return str(result)
        except Exception as e:
            return f"Math Error: Could not compute {expression}."

    @staticmethod
    def _run_calendar() -> str:
        """Returns deterministic system time."""
        now = datetime.datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        time_str = now.strftime("%H:%M:%S")
        day_str = now.strftime("%A")
        return f"Today is {day_str}, {date_str}. The current time is {time_str}."

    @staticmethod
    def _run_wikipedia(query: str) -> str:
        """Fetches a 3-sentence summary from Wikipedia as a fallback knowledge base."""
        if not query or query.strip() == "":
            return "Error: Wikipedia requires a search query."
            
        try:
            # Auto-suggests the best matching page and grabs the summary
            summary = wikipedia.summary(query, sentences=3, auto_suggest=False)
            return summary
        except wikipedia.exceptions.DisambiguationError as e:
            return f"Disambiguation Error: '{query}' is too broad. Options include: {', '.join(e.options[:5])}..."
        except wikipedia.exceptions.PageError:
            return f"Error: No Wikipedia page found for '{query}'."
        except Exception as e:
            return f"Wikipedia Error: {str(e)}"

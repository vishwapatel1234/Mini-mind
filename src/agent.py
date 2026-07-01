import os
import re
from google import genai
from src.tools import AgentTools

class MiniAgent:
    """
    The ReAct (Reasoning and Acting) Loop Engine.
    When RAG confidence is too low, this engine spins up to determine if
    it can answer via Python-executed Logic instead of hallucinating.
    """
    
    SYSTEM_TEMPLATE = """You are MiniMind Agent, an intelligent assistant.
Your goal is to answer the User's question accurately. You have access to the following deterministic tools:

{tool_descriptions}

You DO NOT compute math yourself. You DO NOT guess dates. You DO NOT hallucinate facts.
Instead, use the tools provided.

You must ALWAYS follow this exact loop format internally to think:
Thought: think about what you need to do
Action: the specific tool name to use (e.g. Calculator, Calendar, Wikipedia)
Action Input: the literal input required for the tool

If you know the final answer without needing a tool, OR after you receive the Observation, output:
Final Answer: the definitive answer to the user's question

User Question: {user_question}"""

    def __init__(self, api_key: str = None, api_keys: list[str] = None, model_name: str = "gemini-2.5-flash", fallback_model: str = "gemini-1.5-flash"):
        """Initializes the Agent with the specified Gemini reasoning model and API rotation."""
        if api_key and not api_keys:
            api_keys = [api_key]
            
        if not api_keys:
            raise ValueError("API keys are required to initialize the MiniAgent.")
            
        self.api_keys = api_keys
        self.model_name = model_name
        self.fallback_model = fallback_model
        self.tools = AgentTools()
        self.last_used_tool = None

    def _generate_with_rotation(self, model: str, session_history: str) -> str:
        """Helper to try all API keys for a given model before failing."""
        last_error = None
        for i, key in enumerate(self.api_keys):
            try:
                os.environ["GEMINI_API_KEY"] = key
                client = genai.Client()
                response = client.models.generate_content(
                    model=model,
                    contents=session_history
                )
                return response.text
            except Exception as e:
                last_error = e
                print(f"[MiniAgent] API Key {i+1}/{len(self.api_keys)} failed for model {model}: {e}")
                continue
        raise last_error

    def run(self, question: str, max_iterations: int = 3) -> str:
        """
        Executes the ReAct loop. It sends the prompt to Gemini, parses the "Action",
        triggers the correct Python tool, and sends the "Observation" back up to Gemini.
        """
        self.last_used_tool = None # Reset for new run
        
        # Build the initial prompt 
        prompt = self.SYSTEM_TEMPLATE.format(
            tool_descriptions=self.tools.get_tool_descriptions(),
            user_question=question
        )
        
        # We simulate memory by appending to the prompt string over iterations
        session_history = prompt
        
        for i in range(max_iterations):
            # 1. Ask the LLM to think
            try:
                agent_reply = self._generate_with_rotation(self.model_name, session_history)
            except Exception as e:
                print(f"Primary Agent Model {self.model_name} failed on all keys. Attempting Fallback...")
                try:
                    agent_reply = self._generate_with_rotation(self.fallback_model, session_history)
                except Exception as e2:
                    return f"Agent Generation Error: 429 Quota Exhausted on both keys and both models. Details: {str(e2)}"
                
            # Keep a record of what it reasoned
            session_history += f"\n{agent_reply}"
            
            # Step 5.5: Did it output the Final Answer?
            if "Final Answer:" in agent_reply:
                # Extract everything after "Final Answer:"
                final_answer = agent_reply.split("Final Answer:")[-1].strip()
                return final_answer
                
            # Step 5.2: Parsing Action and Input
            tool_match = re.search(r"Action:\s*(.*)", agent_reply, re.IGNORECASE)
            input_match = re.search(r"Action Input:\s*(.*)", agent_reply, re.IGNORECASE)
            
            if tool_match and input_match:
                tool_name = tool_match.group(1).strip()
                tool_input = input_match.group(1).strip()
                self.last_used_tool = tool_name
                
                # Step 5.3: Tool Execution (PYTHON LAYER)
                print(f"[Agent -> Tool Router] Triggering {tool_name} with input: {tool_input}")
                observation = self.tools.execute_tool(tool_name, tool_input)
                
                # Step 5.4: Observation Injection
                print(f"[Tool Router -> Agent] Returning Observation: {observation}")
                session_history += f"\nObservation: {observation}\n"
                
            else:
                # If the LLM goes off the rails and doesn't format correctly
                session_history += "\Observation: Error - You did not format your response with Action and Action Input. Please fix and try again.\n"
                
        return "Agent Error: Max iterations reached without finding a Final Answer."

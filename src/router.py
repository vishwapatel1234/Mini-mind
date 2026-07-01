import logging
from src.retriever import DocumentRetriever
from src.agent import MiniAgent
from src.prompt_assembler import PromptBuilder
from src.llm_generator import LLMGenerator
from src.query_rewriter import QueryRewriter

class QueryRouter:
    """
    The Dynamic Router for MiniMind.
    Enforces Rule 1 (Always try RAG first) and Rule 2 (Agent only on low confidence).
    Routes User queries to either the Document Retriever Pipeline or the ReAct Agent Layer.
    """

    def __init__(self, retriever: DocumentRetriever, llm: LLMGenerator, agent: MiniAgent, rewriter: QueryRewriter = None, confidence_threshold: float = 0.5):
        """
        Args:
            retriever: The DocumentRetriever connected to ChromaDB.
            llm: The Generator for standard RAG answers.
            agent: The ReAct MiniAgent engine.
            confidence_threshold: Max Cosine distance for strong matches. Lower is closer.
                                  e.g. 0.4 distance = very confident match.
                                  0.8 distance = weak/irrelevant match.
        """
        self.retriever = retriever
        self.llm = llm
        self.agent = agent
        self.rewriter = rewriter
        self.threshold = confidence_threshold
        
        # Rule 4: Log everything for debugging
        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    def route_query(self, user_question: str, chat_history: list = None) -> str:
        """
        Step 1: Accept user query (and optional Streamlit chat history)
        Step 2: RAG Attempt (Embed + Vector Search)
        """
        # Reset State
        self.last_route = "RAG"
        self.agent.last_used_tool = None
        
        # New Phase 11 Logic: Query Rewriting Layer
        if self.rewriter:
            history_str = ""
            if chat_history:
                # Format the last 6 messages for token efficiency
                recent_history = chat_history[-6:]
                history_str = "\n".join([f"{msg['role']}: {msg['content']}" for msg in recent_history])
                
            optimized_query = self.rewriter.rewrite(user_question, chat_history=history_str)
            logging.info(f"Query Optimizer generated: '{optimized_query}' (Original: '{user_question}')")
            search_target = optimized_query
        else:
            search_target = user_question
        
        # Retrieve the chunks AND the distances using our modified base vector engine
        # We need to access ChromaDB's distances native return to determine confidence
        query_vector = self.retriever.embedder.generate_embeddings(search_target)[0]
        documents, metadatas, distances = self.retriever.db_store.search(
            query_embedding=query_vector,
            n_results=4
        )
        
        # Step 3: Confidence Check
        if not distances or len(distances) == 0:
            logging.warning("Database empty. Forcing Agent Route.")
            best_distance = float('inf')
        else:
            best_distance = distances[0]
            logging.info(f"Top RAG Match Distance Score: {best_distance:.4f} (Threshold: {self.threshold})")

        # Step 4: Routing Decision
        if best_distance <= self.threshold:
            # Case 1: Strong Match -> RAG Answer
            self.last_route = "RAG"
            logging.info("🔥 STRONG MATCH. Routing to Document-Centric Pipeline.")
            prompt = PromptBuilder.build_prompt(user_question, documents)
            final_answer = self.llm.answer_question(prompt)
            logging.info("RAG Generation Complete.")
            return final_answer
        else:
            # Case 2: Weak Match -> Agent Logic Starts
            self.last_route = "Agent"
            logging.info("⚠️ WEAK MATCH. Routing away from RAG pipeline into MiniAgent ReAct loop.")
            agent_answer = self.agent.run(question=user_question)
            logging.info("Agent Tool Generation Complete.")
            return agent_answer

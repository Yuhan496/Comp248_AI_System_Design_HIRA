Use Week 9 Lab 3 as the reference structure. 

main.py:
   Replace terminal input/output with a Streamlit UI (refers to Week 10 Lab 2/ui.py).
   Keep build_workflow() and app.invoke(). 
   Remove travel fields, booking confirmation, and automatic PNG export. 
   Show summary, source links, and reflection status.

graph_builder.py:
   Replace the 2 travel nodes with router_agent -> search_agent -> summarization_agent -> reflection_agent.
   Conditional edge after reflection: REVISE -> summarization_agent (one retry maximum); otherwise -> END.
   **Use StateGraph as the orchestrator.

agents.py:  
   router_agent: use ChatGroq to choose LOCAL or PUBMED.
   search_agent: call the matching search function in tools.py.
   summarization_agent: define prompt builder -> LLM with question + retrieved text; include reflection feedback when revising; 
   reflection_agent: prompt LLM to check summary against evidence; return PASS/REVISE and a reason.
   Keep ChatPromptTemplate -> LLM -> invoke() pattern..
   ALSO REFER TO: RAG Exercise 2 for summary prompt/prompt builder/search tools; meta-reasoning example for the feedback/revision idea.

tools.py: 
   Chroma Retriever (RAG Exercise 2: as_retriever().invoke()).
   Pub Med: ESearch -> EFetch -> Convert abstracts to LangChain Document objects with source URLs and titles.
   NOTE: Search Agent calls functions from tools.

prepare_kb.py:
   Refers to RAG Exercise 2.
   Document loader for Medline Plus, text splitter, embedding model, chroma workflow.
   Add persist_directory="./chroma_db"; run ONCE before using the app or again after changing indexed pages. Do not rebuild per question.

config.py:
   CHANGE Groq model name/settings(temperature, etc) if needed



RUN (AFTER IMPLEMENTING THE FUNCTIONS)
--------------------------------------
1. python -m pip install -r requirements.txt
2. Copy .env.example to .env; add GROQ_API_KEY.
3. python prepare_kb.py
4. python -m streamlit run main.py



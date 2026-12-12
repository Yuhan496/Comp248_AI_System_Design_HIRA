import streamlit as st
from research_graph import build_workflow

class ResearchAssistantUI:
    def run(self):

        st.set_page_config(page_title="HIRA - Health Inquiry Research Assistant", page_icon = ":books:")
        st.title(":books: HIRA - Health Inquiry Research Assistant")

        # initialize session state
        if "chat_log" not in st.session_state:
            st.session_state.chat_log = []
        if "pending_question" not in st.session_state:
            st.session_state.pending_question = ""

        for message in st.session_state.chat_log:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        user_input = st.chat_input("Ask a health research question...")
        
        if not user_input:
           return

        st.session_state.chat_log.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        pending = st.session_state.pending_question
        question = pending + "\nUser clarification: " + user_input if pending else user_input

        try:
            result = build_workflow().invoke(
                {"question": question, "original_question": pending or user_input,
                 "clarification": user_input if pending else "", "attempts": 0},
                config={"recursion_limit": 20},
            )
            answer = result.get("reply") or result.get("cited_summary") or "I couldn't find a supported answer."
            if result.get("awaiting_clarification"):
            
                st.session_state.pending_question = question + "\nAssistant asked: " + answer
            else:
                st.session_state.pending_question = ""
                if result.get("low_confidence") and not result.get("reply"):
                    answer = "**Low confidence:** This summary could not be fully verified.\n\n" + answer
                if result.get("error") and result.get("cited_summary") and not result.get("reply"):
                    answer += "\n\n*Note: " + result["error"] + ".*"
        except Exception:
            st.session_state.pending_question = question
            answer = "HIRA couldn't complete that request. Check Groq/Ollama and your retrieval sources, then try again."

        if result.get("utility") is not None and result.get("route_type") == "RESEARCH":
            answer += f"\n\n**Quality Score: {result['utility']:.1f}/100**"

        st.session_state.chat_log.append({"role": "assistant", "content": answer})
        with st.chat_message("assistant"):
            st.markdown(answer)

# running the UI
if __name__ == "__main__":
    ui = ResearchAssistantUI()
    ui.run()
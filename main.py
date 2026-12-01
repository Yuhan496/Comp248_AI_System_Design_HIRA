import streamlit as st

class ResearchAssistantUI:
    def run(self):

        st.set_page_config(page_title="HIRA - Health Inquiry Research Assistant", page_icon = ":books:")
        st.title(":books: HIRA - Health Inquiry Research Assistant")

        # initialize session state
        if "chat_log" not in st.session_state:
            st.session_state.chat_log = []

        # user input box
        user_input = st.chat_input("Ask a health research question...")
        if user_input:
            st.session_state.chat_log.append({"role": "user", "content": user_input})

        # invoking workflow

        # saving responses in chat history  
        
        # display chat history
        for msg in st.session_state.chat_log:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
        


# running the UI
if __name__ == "__main__":
    ui = ResearchAssistantUI()
    ui.run()
from core.gui.gui import build_gui, init_states
from llama_index.llms.deepseek import DeepSeek
from core.gui import conversation
import os

def main():
    build_gui()

    # define electrical variables that might be used 
    initial_values = {key:None for key in ['M', 'Uin', 'Uo', 'P', 
                                           'fs', 'vp', 'vs', 'iL']}
    # initialize st.session_state
    init_states(initial_values)

    # Initialize the LLM model
    llm_model = DeepSeek(
        model="deepseek-chat",
        api_key=os.getenv("DEEPSEEK_API_KEY")
    )

    # Start the conversation interface
    conversation(llm_model)


if __name__ == "__main__":
    main()

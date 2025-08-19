import streamlit as st
from agentic_approach.crew import LatestAiDevelopmentCrew

def run_crew(topic):
    inputs = {"topic": topic}
    result = LatestAiDevelopmentCrew().crew().kickoff(inputs)
    return result

st.set_page_config(page_title="Agentic CrewAI HR Chatbot Builder")

st.title("🤖 Agentic CrewAI App")
st.markdown("Build a secure HR chatbot powered by private internal documents.")

# User input
topic = st.text_input("Enter your chatbot topic", value="Building a secure HR chatbot with private internal documents")

if st.button("Run CrewAI"):
    with st.spinner("Running agentic crew..."):
        try:
            result = run_crew(topic)

            st.success("✅ Crew completed successfully!")
            st.markdown("### 🧠 Final Output:")

            if isinstance(result, dict) and "tasks_output" in result:
                for idx, task in enumerate(result["tasks_output"]):
                    st.subheader(f"📌 Task {idx + 1}: {task.get('name', 'Unnamed Task')}")
                    st.markdown(f"**Description:** {task.get('description', 'No description')}")
                    st.markdown(f"**Agent:** {task.get('agent', 'Unknown')}")
                    st.markdown(f"**Expected Output:** {task.get('expected_output', 'N/A')}")
                    st.markdown("**Summary:**")
                    st.info(task.get("summary", "No summary"))
                    st.markdown("**Output:**")
                    st.markdown(task.get("raw", "No output provided"), unsafe_allow_html=True)
                    st.divider()

                # Show token usage if available
                token_usage = result.get("token_usage", {})
                if token_usage:
                    st.markdown("### 🔢 Token Usage")
                    st.json({
                        "Total Tokens": token_usage.get("total_tokens"),
                        "Prompt Tokens": token_usage.get("prompt_tokens"),
                        "Completion Tokens": token_usage.get("completion_tokens"),
                        "Successful Requests": token_usage.get("successful_requests")
                    })
            else:
                st.warning("⚠️ Unexpected format in result. Showing raw output.")
                st.json(result)

        except Exception as e:
            st.error(f"❌ Crew execution failed: {e}")

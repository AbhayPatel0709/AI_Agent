import math
from dotenv import load_dotenv

from langchain.tools import tool
from langchain_groq import ChatGroq

# ---------------- LOAD ENV ----------------
load_dotenv()

# ---------------- TOOL 1 ----------------
@tool
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression.
    """

    try:
        result = eval(
            expression,
            {"math": math, "__builtins__": {}}
        )

        return str(result)

    except Exception as e:
        return f"Calculation Error: {e}"


# ---------------- TOOL 2 ----------------
@tool
def lookup_user(user_id: int) -> str:
    """
    Lookup user details using user ID.
    """

    mock_db = {
        42: "Name: Alice Johnson, Role: Senior Engineer, Access: Admin",
        85: "Name: Bob Smith, Role: Data Analyst, Access: Standard",
    }

    return mock_db.get(
        int(user_id),
        f"User ID {user_id} not found."
    )


# ---------------- TOOLS ----------------
tools = [calculator, lookup_user]

# ---------------- LLM ----------------
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

# Bind tools directly
llm_with_tools = llm.bind_tools(tools)

# ---------------- CHAT LOOP ----------------
if __name__ == "__main__":

    print("\n🤖 AI Agent Started!")
    print("Type 'exit' to quit.\n")

    while True:

        user_input = input("You: ")

        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        try:

            response = llm_with_tools.invoke(user_input)

            # If tool calls exist
            if response.tool_calls:

                for tool_call in response.tool_calls:

                    tool_name = tool_call["name"]
                    tool_args = tool_call["args"]

                    if tool_name == "calculator":

                        result = calculator.invoke(tool_args)

                    elif tool_name == "lookup_user":

                        result = lookup_user.invoke(tool_args)

                    else:
                        result = "Unknown tool"

                    print(f"\nTool Result: {result}")

            else:
                print(f"\nAgent: {response.content}")

        except Exception as e:
            print(f"\nError: {e}")
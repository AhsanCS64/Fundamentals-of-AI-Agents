import argparse
import os
from getpass import getpass

from ibm_watsonx_ai.foundation_models import ModelInference
from langchain.agents import AgentType
from langchain_community.agent_toolkits import create_sql_agent
from langchain_community.utilities.sql_database import SQLDatabase
from langchain_ibm import ChatWatsonx
from sqlalchemy.engine import URL


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", required=True, help="Question about Chinook")
    args = parser.parse_args()

    # Use the values from MySQL → Connection Information.
    mysql_username = "root"
    mysql_host = "172.21.131.19"
    mysql_port = 3306

    mysql_url = URL.create(
        drivername="mysql+mysqlconnector",
        username=mysql_username,
        password=os.getenv("CHINOOK_MYSQL_PASSWORD") or getpass("MySQL password: "),
        host=mysql_host,
        port=mysql_port,
        database="Chinook",
    )
    db = SQLDatabase.from_uri(mysql_url)

    model = ModelInference(
        model_id="ibm/granite-4-h-small",
        params={
            "max_tokens": 1024,
            "temperature": 0.2,
            "top_p": 0.95,
            "stop": ["\nObservation"],
        },
        credentials={"url": "https://us-south.ml.cloud.ibm.com"},
        project_id="skills-network",
    )

    agent = create_sql_agent(
        llm=ChatWatsonx(watsonx_model=model),
        db=db,
        agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True,
        agent_executor_kwargs={
            "handle_parsing_errors": (
                "If you know the answer, write it on a line "
                "that starts with Final Answer:"
            )
        },
    )

    result = agent.invoke({"input": args.prompt})
    print(result["output"])


if __name__ == "__main__":
    main()
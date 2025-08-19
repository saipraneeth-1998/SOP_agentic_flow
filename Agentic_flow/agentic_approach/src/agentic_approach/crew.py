from crewai import Agent, Task, Crew, Process
from crewai.project import CrewBase, agent, crew, task, before_kickoff, after_kickoff
from crewai.agents.agent_builder.base_agent import BaseAgent
from typing import List
from openai import AzureOpenAI
from dotenv import load_dotenv
import os
import re
import json
import warnings
from langchain_openai import AzureChatOpenAI
from langchain_ollama import LLM



#warnings.filterwarnings("ignore", category=DeprecationWarning)
load_dotenv()

from langchain_openai import AzureChatOpenAI


# Helper function to normalize cloud provider names
def normalize_provider(raw: str):
    PROVIDER_MAP = {
        "aws": "AWS",
        "amazon": "AWS",
        "amazon web services": "AWS",
        "azure": "Azure",
        "microsoft azure": "Azure",
        "gcp": "GCP",
        "google": "GCP",
        "google cloud": "GCP",
        "google cloud platform": "GCP",
        "ibm cloud": "IBM Cloud",
        "oracle": "Oracle Cloud",
        "oracle cloud": "Oracle Cloud"
    }
    if not raw:
        return None
    raw_l = raw.strip().lower()
    for k, v in PROVIDER_MAP.items():
        if k in raw_l:
            return v
    m = re.search(r"(aws|amazon web services|azure|gcp|google cloud|google|ibm cloud|oracle cloud|oracle)", raw_l)
    if m:
        token = m.group(0)
        return PROVIDER_MAP.get(token, token.title())
    return None


@CrewBase
class LatestAiDevelopmentCrew:
    agents_config = r'C:\Users\FL_LPT-752\Desktop\Agentic_pipline_problem_statement\Agentic_flow\agentic_approach\src\agentic_approach\config\agents.yaml'
    tasks_config = r'C:\Users\FL_LPT-752\Desktop\Agentic_pipline_problem_statement\Agentic_flow\agentic_approach\src\agentic_approach\config\tasks.yaml'

    def __init__(self):
        super().__init__()
        self.client = AzureChatOpenAI(
            azure_endpoint=os.getenv("AZURE_API_ENDPOINT"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            api_version="2024-03-01-preview",
            deployment_name=os.getenv("LLM_MODEL_NAME"),
            temperature=0
        )
        self.ollama_llm = LLM(model="ollama/llama3.2:latest", base_url="http://localhost:11434", temperature=0.7)

        self.chosen_cloud = None

    @before_kickoff
    def before_kickoff_function(self, inputs):
        print(f"🚀 [Before Kickoff] Inputs: {inputs}")

        user_cloud = inputs.get("cloud_service") if isinstance(inputs, dict) else None
        chosen = None

        if user_cloud:
            normalized = normalize_provider(str(user_cloud))
            if normalized:
                chosen = normalized
                print(f"📥 Using user-specified cloud provider: {user_cloud} -> normalized to {chosen}")
            else:
                print(f"⚠️ User-specified cloud provider '{user_cloud}' could not be normalized; will attempt auto-detection.")

        if not chosen:
            try:
                # Load tasks_config yaml file to dict if string path
                if isinstance(self.tasks_config, str):
                    import yaml
                    with open(self.tasks_config, "r") as f:
                        tasks_cfg = yaml.safe_load(f)
                else:
                    tasks_cfg = self.tasks_config
                cloud_task_cfg = tasks_cfg.get('cloud_comparison_task')
            except Exception as e:
                cloud_task_cfg = None
                print(f"⚠️ Could not load tasks config or find cloud_comparison_task: {e}")

            if not cloud_task_cfg:
                chosen = "AWS"
                print("⚠️ cloud_comparison_task not found — defaulting to AWS")
            else:
                cloud_task = Task(
                    description=cloud_task_cfg.get("description", "Compare cloud providers and choose best."),
                    expected_output=cloud_task_cfg.get("expected_output", "Return chosen provider name and justification."),
                    agent=self.cloud_service_researcher()
                )
                mini = Crew(
                    agents=[self.cloud_service_researcher()],
                    tasks=[cloud_task],
                    process=Process.sequential,
                    verbose=False
                )
                raw_result = mini.kickoff({})
                print(f"🔍 Raw cloud_comparison_task output:\n{raw_result}")

                chosen = None
                try:
                    if isinstance(raw_result, str):
                        parsed = json.loads(raw_result)
                        chosen = parsed.get("best_provider") or parsed.get("best")
                    elif isinstance(raw_result, dict):
                        chosen = raw_result.get("best_provider") or raw_result.get("best")
                except Exception:
                    pass

                if not chosen:
                    m = re.search(r"\b(AWS|Amazon Web Services|Azure|GCP|Google Cloud|IBM Cloud|Oracle Cloud|Amazon|Google|Oracle|IBM)\b",
                                  str(raw_result), re.IGNORECASE)
                    if m:
                        chosen = m.group(0)
                    else:
                        if isinstance(raw_result, str):
                            lines = [l.strip() for l in raw_result.splitlines() if l.strip()]
                            chosen = lines[0] if lines else "AWS"
                        else:
                            chosen = "AWS"

                chosen = normalize_provider(str(chosen)) or "AWS"

        self.chosen_cloud = chosen
        print(f"✅ Selected Cloud Provider: {self.chosen_cloud}")

        # Replace placeholders in tasks_config
        if isinstance(self.tasks_config, str):
            # Reload YAML
            import yaml
            with open(self.tasks_config, "r") as f:
                tasks_cfg = yaml.safe_load(f)
            for tname, cfg in tasks_cfg.items():
                if isinstance(cfg, dict):
                    for field, value in cfg.items():
                        if isinstance(value, str) and "{cloud_service}" in value:
                            tasks_cfg[tname][field] = value.replace("{cloud_service}", self.chosen_cloud)
            self.tasks_config = tasks_cfg
        else:
            for tname, cfg in self.tasks_config.items():
                if isinstance(cfg, dict):
                    for field, value in cfg.items():
                        if isinstance(value, str) and "{cloud_service}" in value:
                            self.tasks_config[tname][field] = value.replace("{cloud_service}", self.chosen_cloud)

        if isinstance(inputs, dict):
            inputs["cloud_service"] = self.chosen_cloud

        return inputs

    @after_kickoff
    def after_kickoff_function(self, result):
        print(f"📊 [After Kickoff] Final Result: {result}")
        return result

    @agent
    def cloud_service_researcher(self) -> Agent:
        return Agent(
            config=self.agents_config['cloud_service_researcher'],
            verbose=True,
            llm=self.client
        )

    @agent
    def model_researcher(self) -> Agent:
        return Agent(
            config=self.agents_config['model_researcher'],
            verbose=True,
            llm=self.client
        )

    @agent
    def infra_data_architect(self) -> Agent:
        return Agent(
            config=self.agents_config['infra_data_architect'],
            verbose=True,
            llm=self.client
        )

    @agent
    def ai_system_architect(self) -> Agent:
        return Agent(
            config=self.agents_config['ai_system_architect'],
            verbose=True,
            llm=self.client
        )

    @agent
    def risk_fallback_strategist(self) -> Agent:
        return Agent(
            config=self.agents_config['risk_fallback_strategist'],
            verbose=True,
            llm=self.client
        )

    @agent
    def output_evaluation_specialist(self) -> Agent:
        return Agent(
            config=self.agents_config['output_evaluation_specialist'],
            verbose=True,
            llm=self.client
        )

    @agent
    def testing_qa_agent(self) -> Agent:
        return Agent(
            config=self.agents_config['testing_qa_agent'],
            verbose=True,
            llm=self.client
        )

    @agent
    def reporting_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config['reporting_analyst'],
            verbose=True,
            llm=self.client
        )

    @task
    def model_selection_task(self) -> Task:
        cfg = self.tasks_config['model_selection_task']
        return Task(description=cfg["description"], expected_output=cfg["expected_output"], agent=self.model_researcher())

    @task
    def infra_data_design_task(self) -> Task:
        cfg = self.tasks_config['infra_data_design_task']
        return Task(description=cfg["description"], expected_output=cfg["expected_output"], agent=self.infra_data_architect())

    @task
    def architecture_design_task(self) -> Task:
        cfg = self.tasks_config['architecture_design_task']
        return Task(description=cfg["description"], expected_output=cfg["expected_output"], agent=self.ai_system_architect())

    @task
    def risk_fallback_task(self) -> Task:
        cfg = self.tasks_config['risk_fallback_task']
        return Task(description=cfg["description"], expected_output=cfg["expected_output"], agent=self.risk_fallback_strategist())

    @task
    def output_evaluation_task(self) -> Task:
        cfg = self.tasks_config['output_evaluation_task']
        return Task(description=cfg["description"], expected_output=cfg["expected_output"], agent=self.output_evaluation_specialist())

    @task
    def testing_task(self) -> Task:
        cfg = self.tasks_config['testing_task']
        return Task(description=cfg["description"], expected_output=cfg["expected_output"], agent=self.testing_qa_agent())

    @task
    def reporting_task(self) -> Task:
        cfg = self.tasks_config['reporting_task']
        return Task(description=cfg["description"], expected_output=cfg["expected_output"], agent=self.reporting_analyst(), output_file='output/final_report.md')

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=[
                self.cloud_service_researcher(),
                self.model_researcher(),
                self.infra_data_architect(),
                self.ai_system_architect(),
                self.risk_fallback_strategist(),
                self.output_evaluation_specialist(),
                self.testing_qa_agent(),
                self.reporting_analyst(),
            ],
            tasks=[
                self.model_selection_task(),
                self.infra_data_design_task(),
                self.architecture_design_task(),
                self.risk_fallback_task(),
                self.output_evaluation_task(),
                self.testing_task(),
                self.reporting_task(),
            ],
            process=Process.sequential,
            verbose=True
        )

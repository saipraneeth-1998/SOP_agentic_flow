from crew import LatestAiDevelopmentCrew

def run():
    # Ask user for the cloud provider choice
    cloud_service = input("🌥️ Enter your preferred cloud provider (AWS, Azure, GCP, etc.): ").strip()

    # Project topic (can be adapted to any use case)
    inputs = {
        "topic": "Building a secure HR chatbot with private internal documents",
        "cloud_service": cloud_service
    }

    # Run the crew with the chosen provider
    LatestAiDevelopmentCrew().crew().kickoff(inputs)

if __name__ == "__main__":
    run()

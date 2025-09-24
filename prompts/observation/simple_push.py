from models.base_model import ObservationPrompt

def get_observation_prompt(observation):
    image_paths = observation.image_paths
    with_image = True
    if not image_paths:
        with_image = False

    current_role = 'blocker' if observation.agent_id == 0 else 'charger'
    instructions = (
        f"You are playing as the '{current_role}' in the Simple Push environment, a simple 2D competitve game. "
        f"Analyze the game state from the given observation and and make actions to win. "
    )

    rules = (
        "1. The environment contains two moving players (blocker and charger) and target position in a 2D environment.\n"
        "2. The charger's goal is to reach the target location.\n"
        "3. The blocker's goal is to prevent the charger from reaching the target by blocking and pushing.\n"
        "4. At each step:\n"
        "   a. the charger is rewarded based on the distance to the target - smaller the distance, higher the reward.\n"
        "   b. the blocker is rewarded if it is close to the target, "
        "and if the charger is far from the target (the difference of the distances)\n"
        "5. The player with the higher cumulative reward at the end of the game wins.\n"
    )

    control = (
        "Control your player with one of these five actions, "
        "note that your player has momentum (it does not stop instantly):\n"
        "1. <UP>: move one step upward.\n"
        "2. <DOWN>: move one step downward.\n"
        "3. <LEFT>: move one step left.\n"
        "4. <RIGHT>: move one step right.\n"
        "5. <STAY>: stay in the current position."
    )

    obs_information = (
        "Your observation contains the following information:\n"
        f"1. Your current speed is {float(observation.obs[0]), float(observation.obs[1])}.\n"
        # f"2. The target's relative position to you is {float(observation.obs[2]), float(observation.obs[3])}. "
        # f"3. The {'charger' if current_role == 'blocker' else 'blocker'}'s relative position to you "
        # f"is {float(observation.obs[-2]), float(observation.obs[-1])}. "
    )
    image_information = (
        "2. The observation also contains the image representation of the game state.\n"
        "The target is represented by a red x.\n"
        "The charger and blocker are represented by green and blue circles, respectively.\n"
        "The cordinate grid on the image indicates the positions and distances between the players and the target.\n"
    )

    text = (
        f"{instructions}\n\n"
        f"GAME RULES:\n{rules}\n\n"
        f"MOVEMENT CONTROL:\n{control}\n\n"
        f"PLAYER INFORMATION:\n{obs_information}{image_information if with_image else ''}\n\n"
    )

    observation_prompt = ObservationPrompt(text=text, image_paths=image_paths)
    return observation_prompt 
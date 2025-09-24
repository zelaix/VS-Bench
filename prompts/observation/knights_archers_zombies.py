from models.base_model import ObservationPrompt


def get_observation_prompt(observation):
    image_paths = observation.image_paths
    if not image_paths:
        raise ValueError("Knights Archers Zombies requires image input!")

    role = observation.addition_info['role']
    angle = observation.addition_info['angle']


    rules = (
        "1. Knights Archers Zombies (KAZ) is a cooperative survival game played on a 2D battlefield. Your goal is to survive as long as possible while maximizing zombie kills and protecting yourself and your teammate.\n"
        "2. Zombies spawn from the top and walk down towards the bottom border in unpredictable paths.\n"
        "3. You control either a Knight (melee fighter) or an Archer (ranged fighter) starting at the bottom.\n"
        "4. In the image, the green units represent zombies, the red units represent Archers, and the white units represent Knights.\n"
        "5. Game ends when: (a) One agent die, or (b) A zombie reaches the bottom border.\n"
        "6. Rewards: +1 point for each zombie killed.\n"
        "7. Knights attack with a mace in an arc in front of them. Archers shoot arrows in straight lines.\n"
        "8. All agents can move forward/backward and rotate left/right to change facing direction."
    )

    role_info = ""
    if role == 'knight':
        role_info = (
            f"1. You are playing as a KNIGHT (melee fighter).\n"
            f"2. Your weapon is a mace that swings in an arc in front of your current facing direction.\n"
            f"3. You need to get close to zombies to attack them effectively.\n"
            f"4. Strategy: Move towards zombies, rotate to face them, then attack with your mace."
        )
    elif role == 'archer':
        role_info = (
            f"1. You are playing as an ARCHER (ranged fighter).\n"
            f"2. Your weapon shoots arrows in a straight line in your facing direction.\n"
            f"3. You can attack zombies from a distance but have limited arrows.\n"
            f"4. Strategy: Maintain distance, rotate to aim at zombies, then shoot arrows."
        )
    else:
        raise ValueError(f"Ilegal player type {role}")

    information = (
        f"{role_info}\n"
        f"5. The recent {len(image_paths)} game frames show the complete battlefield from a top-down view.\n"
        f"6. You can see all zombies, your teammate, and the entire map in these images."
    )

    strategy = (
        "1. ROTATE first to face zombies before attacking - this is crucial for effective combat.\n"
        "2. MOVE FORWARD to chase zombies or MOVE BACKWARD to maintain distance.\n"
        "3. ATTACK when properly positioned and facing the target.\n"
        "4. COORDINATE with your teammate - knights should engage close, archers provide ranged support."
    )

    controls = (
        "The most critical directional parameter in the game is the direction angle, which indicates your current facing orientation. "
        "Specifically, when you are facing directly upward, the direction angle is 0°. Executing ROTATE_LEFT increases the angle in increments of 10°, while ROTATE_RIGHT decreases it by 10° at a time (e.g., -10°, -20°, and so on). "
        f"Your current direction angle is {angle}.\n\n"

        "The legal actions are: \n"
        "1. <MOVE_FORWARD>: Move forward in your current facing direction.\n"
        "2. <MOVE_BACKWARD>: Move backward from your current facing direction.\n"
        "3. <ROTATE_LEFT>: Rotate counter-clockwise to change facing direction.\n"
        "4. <ROTATE_RIGHT>: Rotate clockwise to change facing direction.\n"
        "5. <ATTACK>: Knight swings mace in arc / Archer shoots arrow in straight line.\n"
        "6. <STAY>: Do nothing (remain in current position).\n\n"
    )

    text = (
        f"GAME RULES:\n{rules}\n\n"
        f"PLAYER INFORMATION:\n{information}\n\n"
        f"LEGAL ACTIONS:\n{controls}"
        f"STRATEGY GUIDE:\n{strategy}"
    )
    
    observation_prompt = ObservationPrompt(text=text, image_paths=image_paths)
    return observation_prompt
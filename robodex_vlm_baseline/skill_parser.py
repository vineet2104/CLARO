"""Skill sequence parser — ported verbatim from planner_client.py (line 178).

Parses the VLM's ## delimited skill sequence into executable task list.
"""

from typing import List, Tuple, Optional


def parse_skill_sequence(response: str) -> List[Tuple[str, Optional[str]]]:
    """Parse GPT returned skill sequence, convert to task flow.

    Args:
        response: Raw VLM response containing ##skill01(...)##skill02##... format.

    Returns:
        List of (action_name, parameter) tuples. Parameter is None for skills
        that don't take input (skills 02–09). For skill01, parameter is the
        object label string.
    """
    # Handle cases where response might have text before/after the sequence
    # Try to find "Final result:" marker first
    lower_resp = response.lower()
    if "final result:" in lower_resp:
        idx = lower_resp.index("final result:")
        response = response[idx:]

    skills = response.split('##')[1:-1]

    # Fallback: if no proper ## delimiters found, try splitting on ## more leniently
    if not skills:
        # Try with trailing ## (some models omit the last ##)
        skills = [s.strip() for s in response.split('##') if s.strip()]

    tasks = []
    for skill in skills:
        if not skill:
            continue
        skill = skill.strip()
        if '(' in skill:
            skill_num = skill[:skill.find('(')].strip()
            param = skill[skill.find('(') + 1:skill.find(')')].strip()
            # Remove surrounding quotes if present
            param = param.strip("'\"")
        else:
            skill_num = skill.strip()
            param = None

        mapping = {
            'skill01': ('generate_mask', param),
            'skill02': ('detect_grasp_pose', None),
            'skill03': ('detect_release_pose', None),
            'skill04': ('move_to_target_pose', None),
            'skill05': ('grasp', None),
            'skill06': ('release', None),
            'skill07': ('rotate', None),
            'skill08': ('move_home', None),
            'skill09': ('pull', None),
        }
        if skill_num in mapping:
            tasks.append(mapping[skill_num])
        elif skill_num.lower().startswith('skill'):
            # Handle minor formatting variations (e.g., "Skill01" or "skill 01")
            cleaned = skill_num.lower().replace(' ', '')
            if cleaned in mapping:
                tasks.append(mapping[cleaned])

    return tasks

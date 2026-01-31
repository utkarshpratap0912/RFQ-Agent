def interrupt_mail_test():
    return {
        "type": "input_required",
        "message": "Please provide one or more company names to analyze",
        "action_request": {
            "args": [],
            "type": "input_required",
            "message": "Please provide one or more company names to analyze",
        },
        "config": {
            "allow_respond": True,
            "allow_accept": True,
            "allow_edit": True,
            "allow_ignore": True,
        },
    }


def clean_input(data:str) -> str:
    return data.replace("{", "{{").replace(
        "}", "}}"
    )
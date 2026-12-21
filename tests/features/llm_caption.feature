Feature: LLM description of LIME and SHAP features
  As a researcher
  I want the local LLM to describe the positive and negative regions
  So that the report explains in words what each model looked at

  # LLM-01
  Scenario Outline: Answer follows the required format
    Given Ollama is running with "gemma4:12b"
    And the <mode> report "result_<mode>_xception_dog.png" from ST-01
    When I call the LLM 2 times with mode "<mode>"
    Then every answer should contain "Model Name:"
    And every answer should contain "Positive Feature Set"
    And every answer should contain "Negative Feature Set"

    Examples:
      | mode |
      | LIME |
      | SHAP |

Feature: Run the analysis pipeline from the command line
  As a researcher
  I want to run PIPELINE.py with my models and images
  So that I get LIME/SHAP reports and the Underspecification Degree JSON

  # UT-10
  Scenario Outline: Required arguments are missing
    When I run the pipeline with arguments "<args>"
    Then the program should exit with code 2
    And it should print a usage message

    Examples:
      | args              |
      | --images img.jpg  |
      | --models model.h5 |
      |                   |

  # IT-03, D-05
  Scenario: Labels file has fewer names than the model has classes
    Given a model with 3 classes that predicts class 2
    And a labels file with 2 lines
    When I run the pipeline with "--lime"
    Then I should get an error saying the labels file is too short

  # IT-04
  Scenario: Ollama is not available
    Given the LLM call fails with a connection error
    When I run the pipeline with "--lime --llm"
    Then the pipeline should finish
    And the report text should start with "[LLM Error]"
    And the JSON result file should still be written

  # IT-05, D-04
  Scenario: Windows-style paths
    Given I am on Windows
    When I run the pipeline with "models\m.h5" and "images\img.png"
    Then the report should be saved as "result_LIME_m_img.png"

  # ST-01
  Scenario: Two real models, two images, LIME and SHAP
    Given models "models/xception.h5" and "models/resnet.h5"
    And images "images/dog.avif" and "images/cat.jpg"
    And their labels files
    When I run the pipeline without --lime/--shap
    Then it should exit with code 0
    And the run folder should contain "result_<LIME|SHAP>_<model>_<image>.png" for all 8 combinations
    And it should contain "combined_lime_results.png" and "combined_shap_results.png"
    And the JSON should have the pair "xception" vs "resnet" for "lime" and "shap"
    And every degree should be between 0 and 1
    And each class-level degree should be the mean of its instance-level degrees

  # ST-02
  Scenario: Only one model with LIME only
    Given model "models/xception.h5" and image "images/cat.jpg"
    When I run the pipeline with "--lime"
    Then it should exit with code 0
    And it should print "must be from 2 models"
    And the JSON "lime" and "shap" should be null
    And only the LIME report should be created

  # ST-03
  Scenario: Results are reproducible
    Given the same command as ST-01
    When I run the pipeline twice
    Then every instance-level degree should match within 0.000001

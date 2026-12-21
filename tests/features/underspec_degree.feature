Feature: Underspecification Degree (cosine distance)
  As a researcher
  I want the cosine distance between two models' LIME and SHAP masks
  So that I can measure how differently the models look at the same image

  # UT-01..UT-03
  Scenario Outline: Distance between two binary masks
    Given mask A is <mask_a>
    And mask B is <mask_b>
    When I compute the cosine distance for image "cat"
    Then the distance should be approximately <distance>

    Examples:
      | mask_a    | mask_b    | distance |
      | [1,1,0,0] | [1,1,0,0] | 0.0      |
      | [1,0,0,0] | [0,1,0,0] | 1.0      |
      | [1,1,0,0] | [1,0,1,0] | 0.5      |

  # UT-04
  Scenario: Distance is symmetric and bounded
    Given 100 random pairs of binary masks with at least one True pixel
    When I compute the cosine distance for every pair in both directions
    Then d(A,B) should equal d(B,A)
    And every distance should be between 0 and 1

  # UT-05, D-03
  Scenario: A model has no positive features
    Given mask A has no True pixels
    And mask B is [1,0,0,0]
    When I compute the cosine distance for image "cat"
    Then a ValueError should be raised

  # UT-11, D-10
  Scenario: Only implemented distance methods are accepted
    When I run the pipeline with "--method other"
    Then the CLI should reject it, or a working distance function should be used

  # IT-01
  Scenario: Two identical models
    Given models "a" and "b" with the same weights
    When I run the pipeline on one image with LIME and SHAP
    Then the JSON should have one pair "a" vs "b" for "lime" and for "shap"
    And every instance-level and class-level degree should be approximately 0

  # IT-02, D-02
  Scenario: Models with different input sizes
    Given model "small" with input 32x32 and model "big" with input 64x64
    When I run the pipeline on one image with "--lime"
    Then the pipeline should give a distance instead of crashing

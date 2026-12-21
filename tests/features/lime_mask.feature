Feature: LIME and SHAP masks and model type
  As a researcher
  I want the top positive and negative super-pixels of an explanation
  So that the overlay and distance use the features that matter most

  # UT-06
  Scenario: LIME positive and negative features are separated
    Given a LIME explanation with segments [[0,1],[2,3]]
    And the weights for the top label are {0: 0.5, 1: -0.3, 2: 0.2, 3: -0.1}
    When I extract the LIME masks with num_features 5
    Then the positive mask should be [[True,False],[True,False]]
    And the negative mask should be [[False,True],[False,True]]

  # UT-07
  Scenario: Only the strongest N LIME features are kept
    Given an explanation with 10 positive and 10 negative weights
    When I extract the LIME masks with num_features 5
    Then the positive mask should cover the 5 highest weights
    And the negative mask should cover the 5 most negative weights
    And no pixel should be in both masks

  # UT-08
  Scenario: SHAP values are averaged over RGB and over each super-pixel
    Given segments [[0,0],[1,1]]
    And pixel SHAP values whose RGB means are [[1.0, -0.2], [-0.5, 0.1]]
    When I extract the SHAP masks with num_features 5
    Then the top row should be positive
    And the bottom row should be negative

  # UT-09
  Scenario Outline: Detect binary and multi-class models
    Given a model with output shape <shape>
    When I ask for the number of classes
    Then I should get <num_classes> and is_binary <is_binary>

    Examples:
      | shape      | num_classes | is_binary |
      | (None, 1)  | 1           | True      |
      | (None, 10) | 10          | False     |

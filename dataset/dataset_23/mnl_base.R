setwd("C:/Delphos/MT-Delphos-significance/dataset/dataset_23")

library(apollo)

apollo_initialise()

# Model configuration
apollo_control = list(
  modelName = "linear_additive",
  modelDescr = "Linear additive MNL",
  indivID = "RESP_ID",
  outputDirectory = "output",
  panelData = TRUE,
  nCores = 1
)

# Load database
database = read.csv("SP_data_VTT2022_car_exp1A_formatted.csv")

# Parameter initialisation
apollo_beta = c(
  asc_a = 0,
  asc_b = 0,
  b_time = 0,
  b_cost = 0
)

# Fixed parameters
apollo_fixed = c("asc_b")

# Validate inputs
apollo_inputs = apollo_validateInputs()

# Define choice probabilities
apollo_probabilities = function(
    apollo_beta,
    apollo_inputs,
    functionality = "estimate"
) {
  
  apollo_attach(apollo_beta, apollo_inputs)
  on.exit(apollo_detach(apollo_beta, apollo_inputs))
  
  P = list()
  
  # Utility functions
  V = list()
  
  V[["L"]] = asc_a + b_time * TIME_MIN_L + b_cost * COST_L
  V[["R"]] = asc_b + b_time * TIME_MIN_R + b_cost * COST_R
  
  # MNL settings
  mnl_settings = list(
    alternatives = c(L = 1, R = 2),
    avail = list(L = av_1, R = av_2),
    choiceVar = CHOICE,
    utilities = V
  )
  
  # Choice probabilities
  P[["model"]] = apollo_mnl(mnl_settings, functionality)
  
  # Panel likelihood
  P = apollo_panelProd(P, apollo_inputs, functionality)
  
  P = apollo_prepareProb(P, apollo_inputs, functionality)
  
  return(P)
}

# Model estimation
model = apollo_estimate(
  apollo_beta,
  apollo_fixed,
  apollo_probabilities,
  apollo_inputs
)

# Display and save results
apollo_modelOutput(model)
apollo_saveOutput(model)

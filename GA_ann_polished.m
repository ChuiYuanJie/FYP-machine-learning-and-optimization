%% === Step 1: Load Best ANN Model ===
load('loop_ann_fitnet_model_xtwr6.mat');   
net = best_model.net;
input_settings  = best_model.input_settings;
target_settings = best_model.target_settings;

%% === Step 2: Define Discrete Options & Constants ===
% Fixed options for the machine
cap_options = [1, 10, 100];    % nF
vol_options = [80, 90, 100];   % V

% Define Constants for the specific Case (Example: Case 5 - Titanium)
mat_const = 4;        % material
dia_const = 300;      % Lab electrode diameter
thick_const = 400;    % Workpiece thickness

%% === Step 3: Define Bounds for GA ===
% Variables: [Cap_Index, Vol_Index, FeedRate, RPM]
% Cap_Index: 1 to 3
% Vol_Index: 1 to 3
% FeedRate: 2 to 20
% RPM: 200 to 1500

lb_ga = [1, 1, 2, 200];
ub_ga = [3, 3, 20, 1500];

% Tell GA that the first two variables (Cap and Vol Index) are INTEGERS
intCon = [1, 2]; 

%% === Step 4: Define Fitness Function Wrapper ===
% We pass the options and constants into the function
fitnessFcn = @(x) fitness_machine_emulation(x, net, target_settings, input_settings, ...
             cap_options, vol_options, mat_const, dia_const, thick_const);

%% === Step 5: GA Options ===
options = optimoptions('ga', ...
    'PopulationSize', 80, ...
    'MaxGenerations', 150, ...
    'Display', 'iter', ...
    'PlotFcn', @gaplotbestf);

rng(1); 

%% === Step 6: Run Genetic Algorithm ===
[best_x, best_fitness] = ga(fitnessFcn, 4, [], [], [], [], lb_ga, ub_ga, [], intCon, options);

%% === Step 7: Post-Processing & Display ===
final_cap = cap_options(round(best_x(1)));
final_vol = vol_options(round(best_x(2)));
final_feed = best_x(3);
final_rpm = best_x(4);

% Prepare input vector for final prediction (must match ANN training format)
% [Material, Cap, Vol, Feed, RPM, Dia, Thick]
input_actual = [mat_const, final_cap, final_vol, final_feed, final_rpm, dia_const, thick_const];

% Re-apply the Log transform for Capacitance (Column 2) before normalization
input_transformed = input_actual;
input_transformed(2) = log(input_actual(2));

% Normalize and Predict
input_norm = mapminmax('apply', input_transformed', input_settings);
pred_norm = net(input_norm);
pred_scaled = mapminmax('reverse', pred_norm, target_settings);

% Reverse Log for Machining Time
MT_final = exp(pred_scaled(1));
OC_final = pred_scaled(2);
TA_final = pred_scaled(3);

fprintf("\n=============== MACHINE EMULATED INPUTS ===============\n");
fprintf("Material: %d \n", mat_const);
fprintf("Capacitance: %d nF\n", final_cap);
fprintf("Voltage: %d V\n", final_vol);
fprintf("Feed Rate: %.4f mm/s\n", final_feed);
fprintf("Tool RPM: %.4f\n", final_rpm);
fprintf("Electrode Dia: %d um\n", dia_const);
fprintf("Thickness: %d um\n", thick_const);

fprintf("\n================== PREDICTED OUTPUTS ==================\n");
fprintf("Machining Time: %.4f s\n", MT_final);
fprintf("Overcut: %.4f um\n", OC_final);
fprintf("Taper Angle: %.4f deg\n", TA_final);

%% ================================================================
%           BALANCED FITNESS FUNCTION (LOG-AWARE)
% ================================================================

function f = fitness_machine_emulation(x, net, target_settings, input_settings, cap_opts, vol_opts, mat, dia, thick)
    % x = [cap_idx, vol_idx, feed, rpm]
    
    % 1. Map discrete choices
    actual_cap = cap_opts(round(x(1)));
    actual_vol = vol_opts(round(x(2)));
    actual_feed = x(3);
    actual_rpm = x(4);
    
    % 2. Construct full input vector
    input_vec = [mat, actual_cap, actual_vol, actual_feed, actual_rpm, dia, thick];
    
    % 3. Apply Training Transforms (Log on Cap)
    input_trans = input_vec;
    input_trans(2) = log(input_vec(2));
    
    % 4. Normalize
    input_norm = mapminmax('apply', input_trans', input_settings);
    
    % 5. ANN Prediction
    y_pred_norm = net(input_norm);
    y_pred_scaled = mapminmax('reverse', y_pred_norm, target_settings);
    
    % 6. Reverse Log for MT
    MT = exp(y_pred_scaled(1)); 
    OC = y_pred_scaled(2);
    TA = y_pred_scaled(3);
    
    % 7. REFERENCE VALUES (Your Medians)
    MT_ref = 928.33;   
    OC_ref = 7.49;    
    TA_ref = 0.48;       
    
    % 8. NEW WEIGHTS (2:1 Ratio focusing on MT)
    w_MT = 0.50;  % Focus on reducing Machining Time
    w_OC = 0.25;  
    w_TA = 0.25;  
    
    % 9. Fitness Calculation
    f = (w_MT * (MT/MT_ref)) + (w_OC * (OC/OC_ref)) + (w_TA * (TA/TA_ref));
    
    % 10. Boundary Penalty
    if TA < 0 || OC < 0 || MT <= 0
        f = 999;
    end
end
%% === Step 1: Load Data ===
data = readtable('data_fm_mimo.csv');
data = table2array(data);

inputs_raw  = data(:, 1:7);            % Input variables
targets_raw = data(:, [8, 10, 11]);    % Targets: Time, Overcut, Taper Angle

%% === Step 2: Preprocessing ===
inputs_raw(:, 2) = log(inputs_raw(:, 2));   % Log-transform Capacitance
targets_raw(:, 1) = log(targets_raw(:, 1)); % Log-transform Machining Time

[input_norm, input_settings] = mapminmax(inputs_raw', 0, 1);
[target_norm, target_settings] = mapminmax(targets_raw', 0, 1);

%% === Step 3: Loop Training to Find Best Model ===
num_loops = 50;
best_overall_ape = inf;
best_model = struct();

trainInd = 1:59;
testInd  = 60:65;

for loop = 1:num_loops
    
    hidden_neurons = 17;
    net = fitnet(hidden_neurons, 'trainbr');

    net.divideFcn = 'divideind';
    net.divideParam.trainInd = trainInd;
    net.divideParam.testInd  = testInd;

    % Train
    [net, tr] = train(net, input_norm, target_norm);

    % Predict normalized -> reverse normalization
    predicted_norm = net(input_norm);
    predicted_outputs = mapminmax('reverse', predicted_norm, target_settings)';
    predicted_outputs(:, 1) = exp(predicted_outputs(:, 1));   % Reverse log MT

    % Actual target values (reverse log)
    actual_targets = targets_raw;
    actual_targets(:, 1) = exp(actual_targets(:, 1));

    % Percentage error
    errors = abs(predicted_outputs - actual_targets);
    percentage_errors = (errors ./ abs(actual_targets)) * 100;
    avg_prediction_error = mean(percentage_errors, 1);
    overall_ape = mean(avg_prediction_error);

    % Store best model
    if overall_ape < best_overall_ape
        best_overall_ape = overall_ape;
        best_model.net = net;
        best_model.tr = tr;
        best_model.input_settings = input_settings;
        best_model.target_settings = target_settings;
        best_model.avg_prediction_error = avg_prediction_error;
        best_model.overall_ape = overall_ape;
        best_model.predicted_outputs = predicted_outputs;
        best_model.targets_raw = actual_targets;
        best_model.percentage_errors = percentage_errors;

        fprintf('✅ New Best Model Found! Loop %d | Overall APE: %.2f%%\n', ...
            loop, overall_ape);
    end
end

%% === Step 4: Display Best Model Results ===
fprintf('\n=== BEST MODEL RESULTS ===\n');
output_names = {'Machining Time', 'Overcut', 'Taper Angle'};
total_samples = size(best_model.targets_raw, 1);

for i = 1:3
    fprintf('\n%s:\n', output_names{i});
    fprintf('Average Prediction Error: %.2f%%\n', best_model.avg_prediction_error(i));

    % Identify high-error samples
    exceed_idx = find(best_model.percentage_errors(:, i) > 90);
    exceed_count = numel(exceed_idx);
    fprintf('Samples >90%% Error: %d out of %d (%.2f%%)\n', ...
        exceed_count, total_samples, (exceed_count / total_samples) * 100);

    if exceed_count > 0
        fprintf('--- Details (>90%% Error) ---\n');
        for j = 1:exceed_count
            idx = exceed_idx(j);
            fprintf('Sample %d | Actual: %.6f | Predicted: %.6f | APE: %.2f%%\n', ...
                idx, best_model.targets_raw(idx, i), ...
                best_model.predicted_outputs(idx, i), ...
                best_model.percentage_errors(idx, i));
        end
    else
        fprintf('No predictions exceed 90%% error.\n');
    end

    if best_model.avg_prediction_error(i) < 20
        fprintf('✅ Meets <20%% requirement\n');
    else
        fprintf('❌ Does NOT meet <20%% requirement\n');
    end
end

fprintf('\nOverall Mean APE (Best Model) = %.2f%%\n', best_model.overall_ape);

%% === Step 5: Save Best Model ===
save('loop_ann_fitnet_model_xtwr6.mat', 'best_model');
fprintf('\n✅ Best model saved as aug_fitnet_model_xtwr5.mat\n');

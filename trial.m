%% === Step 1: Load Best Model ===
load('loop_ann_fitnet_model_xtwr6.mat');

output_names = {'Machining Time', 'Overcut', 'Taper Angle'};
total_samples = size(best_model.targets_raw, 1);

trainInd = 1:85;
testInd = 86:100;

sample_labels = strings(total_samples, 1);
sample_labels(trainInd) = "Train";
sample_labels(testInd) = "Test";

%% === Step 2: 1-to-1 Scatter Plots ===
figure('Color','w');

for i = 1:3
    subplot(1,3,i);
    scatter(best_model.targets_raw(:,i), best_model.predicted_outputs(:,i), ...
        45, 'filled', 'MarkerFaceColor',[0.2 0.6 0.8], 'MarkerEdgeColor','k');
    hold on;

    min_val = min(best_model.targets_raw(:,i));
    max_val = max(best_model.targets_raw(:,i));

    plot([min_val max_val], [min_val max_val], 'r--', 'LineWidth', 1.3);
    
    xlabel('Actual', 'FontWeight','bold');
    ylabel('Predicted', 'FontWeight','bold');
    title(output_names{i}, 'FontWeight','bold');
    grid on; box on;
end

sgtitle('1-to-1 Actual vs Predicted Comparison', 'FontWeight','bold');

%% === Step 3: Actual vs Predicted Per Sample ===
colors = {[0 0.45 0.74], [0.85 0.33 0.10]};  % Blue & Orange

for i = 1:3
    figure('Color','w');
    
    plot(1:total_samples, best_model.targets_raw(:,i), '-o', ...
        'Color', colors{1}, 'LineWidth', 1.6, ...
        'MarkerFaceColor', colors{1}, 'MarkerEdgeColor','k', 'MarkerSize',5);
    hold on;

    plot(1:total_samples, best_model.predicted_outputs(:,i), '-s', ...
        'Color', colors{2}, 'LineWidth', 1.6, ...
        'MarkerFaceColor', colors{2}, 'MarkerEdgeColor','k', 'MarkerSize',5);

    title(['Actual vs Predicted for ', output_names{i}], ...
        'FontWeight','bold', 'FontSize',14);

    xlabel('Sample Index', 'FontWeight','bold', 'FontSize',12);
    ylabel('Value', 'FontWeight','bold', 'FontSize',12);

    legend({'Actual','Predicted'}, 'Location','best', 'FontSize',11, 'Box','off');
    grid on; box on;
end

%% === Step 4: Export Actual & Predicted to Excel ===
export_filename = 'aug_annmodel_results6.xlsx';

for i = 1:3
    data_table = table( ...
        (1:total_samples)', ...
        sample_labels, ...
        best_model.targets_raw(:,i), ...
        best_model.predicted_outputs(:,i), ...
        'VariableNames', {'Sample_Index', 'Set', 'Actual', 'Predicted'} );
    
    writetable(data_table, export_filename, 'Sheet', output_names{i});
end

%% === Step 5: Export Scatter Data ===
for i = 1:3
    scatter_table = table(best_model.targets_raw(:,i), ...
                          best_model.predicted_outputs(:,i), ...
                          'VariableNames', {'Actual','Predicted'});
    writetable(scatter_table, export_filename, 'Sheet', [output_names{i},'_Scatter']);
end

disp(['✅ All data exported successfully to "', export_filename, '".']);

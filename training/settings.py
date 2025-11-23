# -*- coding: utf-8 -*-
import os
import argparse
from datetime import datetime

class Settings:
    def __init__(self):
        self.args = self.parse_arguments()
        self.check_priorization()
        self.validate_directories()
        self.create_directories()
        self.tensorboard_name = self.generate_tensorboard_name()

    def parse_arguments(self):
        parser = argparse.ArgumentParser(description='Process training settings.')

        parser.add_argument('--train_data', type=str, required=True, help='path to the train data folder to be used')
        parser.add_argument('--test_data',type=str, required=False, help='path to the test data folder to be used')
        parser.add_argument('--val_data',type=str, required=False, help='path to the validation data folder to be used')
        parser.add_argument('--tb_dir', type=str, default='tensorboard_logs')
        parser.add_argument('--output', type=str, default='./result', help='path to the folder to save file to')
        parser.add_argument('--tb_dir', type=str, default='./tensorboard', help='path to the tensorboard directory')
        # Tensorboard
        parser.add_argument('--allow_tb', type=bool, default=True, help='path to the tensorboard directory')
        # Cross-Validation
        parser.add_argument('--use_cross_valid', type=bool, default=False, help='The ratio of data allocated for validation')
        parser.add_argument('--test_ratio', type=float, required=False, help='The ratio of data allocated to testing, if only providing one training set')
        parser.add_argument('--val_ratio', type=float, required=False, help='The ratio of data allocated for validation')
        parser.add_argument('--folds', type=int, required=False, help='The number of fold to perform during cross validation, standard value: 5.')
        parser.add_argument('--val_idx', type=int, required=False, help='The index of the validation fold')
        parser.add_argument('--test_idx', type=int, required=False, help='The index of the test fold')
        # Priorization settings
        parser.add_argument('--priorization', type=str, default='uniform', help='chose between the different type of optimization. uniform, PER or grad.')
        # PER settings
        parser.add_argument('--alpha', type=float, required=False, help='Alpha parameter as in PER by Schaul. (a value between 0 and +inf)')
        parser.add_argument('--beta', type=float, required=False, help='Beta parameter as in PER by Schaul. (a value between 0 and +inf)')
        parser.add_argument('--epsilon', type=float, default = 0.0000001, help='Epsilon as in PER by Schaul.')
        parser.add_argument('--per_refresh_rate', type=int, required=False, help='Amount of steps after which the priorization weights have to be refreshed.')
        parser.add_argument('--update_batchsize', type=int, required=False, help='Size of the batch when updating weights')
        # Evidential DL settings
        parser.add_argument('--evd_coeff', type=float, required=False, help='Evidential Deep Learning coefficient')
        # Grad settings
        parser.add_argument('--superbatch_size', type=int, required=False, help='size of the super batch if using gradient upper-bound priorization scheme')
        # Co-Teaching settings
        parser.add_argument('--tau', type=float, required=False, help='error estimate')
        parser.add_argument('--k_iter', type=int, required=False, help='iteration after which the network starts to overfit outliers')
        # Data settings
        parser.add_argument('--max_sequence_size', type=int, default='12', help='number of points used to predict the outputs')
        parser.add_argument('--forecast', type=int, default='1', help='number of points to predict')
        parser.add_argument('--trajectory_length', type=int, default='20', help='size of the trajectory window')
        parser.add_argument('--input_dim', type=int, default='5', help='size of the input sample: using x,y,z coordinates as a data-point means input_dim = 3.')
        parser.add_argument('--output_dim', type=int, default='3', help='size of the sample to predict: predicting x, y, z velocities means output_dim = 3.')
        parser.add_argument('--timestamp_idx', type=int, required=False, help='Index of the timestamp if present in the data')
        parser.add_argument('--continuity_idx', type=int, required=False, help='Index of the continuity bit if present in the data')
        # Reader
        parser.add_argument('--reader_mode', type=str, default='classic', help='Chose the reader you want to use: classic, seq2seq, continuous_seq2seq')
        # Training settings
        parser.add_argument('--batch_size', type=int, default='32', help='size of the train batch')
        parser.add_argument('--val_batch_size', type=int, help='size of the validation batch')
        parser.add_argument('--val_traj_batch_size', type=int, default = 1000, help='size of the trajectory validation batch')
        parser.add_argument('--test_batch_size', type=int, required=False, help='size of the test batch')
        parser.add_argument('--test_traj_batch_size', type=int, required=False, help='size of the trajectory test batch')
        parser.add_argument('--max_iterations', type=int, default='10000', help='maximum number of iterations')
        parser.add_argument('--log_frequency', type=int, default='25', help='Loging frequency in batch.')
        parser.add_argument('--learning_rate', type=float, default='0.005', help='the learning rate')
        parser.add_argument('--dropout', type=float, default='0.1', help='the drop rate')
        parser.add_argument('--optimizer', type=str, default='adam', help='the type of optimizer to use')
        parser.add_argument('--decay_mode', type=str, default='none', help='the type of learning rate decay to use. Set it to none for no decay.')
        parser.add_argument('--loss', type=str, default='L2', help='the loss to perform the regression with')
        # Decay Settings
        parser.add_argument('--decay_steps', type=int, required=False, help='depends on decay_type.')
        parser.add_argument('--decay_rate', type=float, required=False, help='depends on decay type.')
        parser.add_argument('--decay_values', nargs='+', required=False, help='the values of the piecewise constant decay. (a list).')
        parser.add_argument('--decay_boundaries', nargs='+', required=False, help='the boundaries of the piecewise constant decay. (a list).')
        parser.add_argument('--end_learning_rate', type=float, required=False, help='the final leanring rate value of the polynomial decay.')
        parser.add_argument('--decay_power', type=float, required=False, help='the power value of the polynomial decay.')
        # Model
        parser.add_argument('--model', type=str, help='the name of the model check code for available models')
        parser.add_argument('--restore', type=bool, required=False, default=False, help='use a pretrained model as weights for ours.')
        parser.add_argument('--weight_path', type=str, required=False, default='.', help='path to the weights')

        return parser.parse_args()

    def validate_directories(self):
        for dir_path in [self.args.train_data, self.args.test_data, self.args.val_data]:
            if dir_path and not os.path.isdir(dir_path):
                raise ValueError(f"Directory {dir_path} does not exist.")

    def create_directories(self):
        for dir_path in [self.args.output, self.args.tb_dir]:
            if not os.path.exists(dir_path):
                os.makedirs(dir_path)

    def generate_tensorboard_name(self):
        # Customize this as per your requirements
        return f"{self.args.model}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    def check_priorization(self):
	priorisation = self.args.priorization.lower()
        if priorization == 'uniform':
            return
        elif priorization == 'per':
            if self.alpha and self.beta and self.update_batchsize and self.per_refresh_rate:
		return
            raise ValueError('Please set the alpha, beta, update_batchsize and per_refresh_rate parameter when using the PER')
        elif priorization == 'grad':
            if self.superbatch_size:
		return
            raise ValueError('Please set the superbatch_size parameter when using the GRAD')
        raise ValueError(f"Unknown priorization mode: '{priorisation}', currently supported mode are uniform (default), GRAD and PER.")


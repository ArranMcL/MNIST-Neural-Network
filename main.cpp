#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <SDL3/SDL.h>
#include <cmath>
#include <array>
#include <ctime>
#undef main

class Image {
public:
	//Input layer for each image
	float data[28][28];
	//Expected result from forward pass of network
	int label;
};

//Used to draw handwritten numbers
class Pixel {
public:
	int x, y;
	float v;
	SDL_FRect obj;
	void innit(int a, int b) {
		obj.x = a;
		obj.y = b;
		x = a + 10;
		y = b + 10;
	}
	Pixel() {
		obj.x = 0;
		obj.y = 0;
		obj.w = 20;
		obj.h = 20;
		x = 0;
		y = 0;
		v = 0;
	}
	void shade(int mX, int mY) {
		float dis = (255 - (std::sqrt(std::pow((x - mX), 2) + std::pow((y - mY), 2)) * 7)) / 255;
		if (dis > v) v = dis;
	}
	void render(SDL_Renderer* renderer) {
		SDL_SetRenderDrawColor(renderer, v * 255, v * 255, v * 255, 255);
		SDL_RenderFillRect(renderer, &obj);
	}
};

// ----------------------
//  Constants / Globals
// ----------------------

constexpr double RELU_ALPHA = 0.1;
constexpr double MOMENTUM = 0.9;

//Function headers
Image* drawNumber(bool, Image*);
double sig(double);
double sig_prime(double);
void softmax(const double[10], double[10]);
double leakyrelu(double);
double leakyrelu_prime(double);
double wb_innit(int);
std::ifstream& goToLine(std::ifstream&, unsigned int);
void runImage(Image*, float[10][785], float[10][11], std::array<float, 7962>&, bool);
void resetWeightsAndBiases(float[10][785], float[10][11]);

int main() {

	//SDL Setup
	SDL_Init(SDL_INIT_VIDEO | SDL_INIT_EVENTS);

	std::srand(std::time(NULL));

	//INPUT LAYER = 784
	Image* inputLayer = new Image;
	//HIDDEN LAYER = 10
	auto hiddenLayer = new float[10][785];
	//OUTPUT LAYER = 10
	auto outputLayer = new float[10][11];
	//Average neg gradient of the cost funtion
	std::array<float, 7962> trainingOutput;
	trainingOutput.fill(0);


	//-------------------------------------
	//SAVE DATA STRUCT = w1,...,w784,b x 10
	//					 w1,...,w10,b x 10
	//-------------------------------------

	//Innitialises layers from csv file
	std::ifstream fin;

	fin.open("weights+biases.csv");

	char dummy;
	for (int i = 0; i < 10; i++) {
		for (int j = 0; j < 785; j++) {
			fin >> hiddenLayer[i][j];
			if (i < (785 - 1))
				fin >> dummy;
		}
	}
	for (int i = 0; i < 10; i++) {
		for (int j = 0; j < 11; j++) {
			fin >> outputLayer[i][j];
			if (i < (11 - 1))
				fin >> dummy;
		}
	}

	fin.close();
	system("CLS");

	//Get user input
	std::string command;
	while (command != "5") {
		system("CLS");
		std::cin.clear();
		command = "";

		std::cout << "Select Task" << std::endl << "(1) Draw Image" << std::endl << "(2) Batch train MNIST data" << std::endl << "(3) Reset weights and biases" << std::endl << "(4) Run on unseen test data" << std::endl << "(5) Exit" << std::endl;
		std::cin >> command;
		system("CLS");

		//Gets user to draw a number and runs it through the network
		if (command == "1") {
			drawNumber(false, inputLayer);
			runImage(inputLayer, hiddenLayer, outputLayer, trainingOutput, true);

			trainingOutput.fill(0);
		}
		//Gets training data from MNIST and runs it through the network
		if (command == "2") {
			int images = 0;
			int startIndex = 0;
			int batchSize = 0;
			float trainingRate = 1;
			int passes = 0;

			//Gets user input
			std::cout << "Enter the total number of images to train on (Divided into batches later) (DONT ENTER 0): ";
			std::cin >> images;
			std::cout << "Enter no. of images per batch: ";
			std::cin >> batchSize;
			std::cout << "Enter start index (1-" << 60000 - images << "): ";
			std::cin >> startIndex;
			std::cout << "Enter training rate: ";
			std::cin >> trainingRate;
			std::cout << "Enter passes: ";
			std::cin >> passes;

			//Opens file and goes to correct start index 
			std::ifstream mnist;
			mnist.open("mnist_train.csv");

			for (int e = 0; e < passes; e++) {
				trainingRate /= 2;
				char graph[20][20] = {
	{' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '},
	{' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '},
	{' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '},
	{' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '},
	{' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '},
	{' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '},
	{' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '},
	{' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '},
	{' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '},
	{' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '},
	{' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '},
	{' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '},
	{' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '},
	{' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '},
	{' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '},
	{' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '},
	{' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '},
	{' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '},
	{' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '},
	{' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '},
				};
				int g = 0;
				float cost = 1;
				float hold = 0;
				int correctResults = 0;
				int gChunk = images / 20;
				goToLine(mnist, startIndex);
				std::string line, item;
				system("CLS");

				//Reads image inputs it to the network
				for (int b = 1; b <= images; b++) {

					int i = 0, j = 0;
					std::getline(mnist, line);
					std::istringstream s(line);
					std::getline(s, item, ',');

					//Gets input layer from MNIST
					inputLayer->label = stoi(item);
					while (std::getline(s, item, ',')) {
						inputLayer->data[j][i] = stof(item) / 255;
						j++;
						if (j == 28) {
							i++;
							j = 0;
						}
					}

					//Network input returning training output
					runImage(inputLayer, hiddenLayer, outputLayer, trainingOutput, false);
					hold += trainingOutput[7960];
					correctResults += trainingOutput[7961];

					//If batch complete update weights and biases before next batch
					if (b % batchSize == 0) {
						int n = 0;
						for (int i = 0; i < 10; i++) {
							for (int j = 0; j < 785; j++) {
								hiddenLayer[i][j] += -trainingRate * cost * (trainingOutput[n] / batchSize);
								n++;
							}
						}
						for (int i = 0; i < 10; i++) {
							for (int j = 0; j < 11; j++) {
								outputLayer[i][j] += -trainingRate * cost * (trainingOutput[n] / batchSize);
								n++;
							}
						}
						trainingOutput.fill(0);
					}


					if (b % gChunk == 0) {
						//Update graph
						cost = hold / gChunk;
						hold = 0;
						int gCost = cost * 20;
						if (gCost > 20) gCost = 20;
						if (gCost < 0) gCost = 0;
						graph[20 - gCost][g] = 'x';
						g++;
						system("CLS");

						//Display graph
						for (int i = 0; i < 20; i++) {
							for (int j = 0; j < 20; j++) {
								std::cout << graph[i][j] << " ";
							}
							std::cout << std::endl;
						}
					}
				}
				std::cout << "\nLast Cost: " << cost << "\nImages Identified Correctly: " << correctResults << "/" << images;
				std::cout << "\nPress enter to continue...";
				std::cin.ignore();
				std::cin.get();
			}
			//Close
			mnist.close();
		}

		//Resets weights and biases
		if (command == "3") resetWeightsAndBiases(hiddenLayer, outputLayer);
		//Run 10000 test images through the network 
		if (command == "4") {
			//Opens file and goes to correct start index 
			std::ifstream mnist;
			mnist.open("mnist_test.csv");
			goToLine(mnist, 1);
			std::string line, item;
			system("CLS");

			float hold = 0;
			int correctResults = 0;

			for (int b = 1; b <= 10000; b++) {

				int i = 0, j = 0;
				std::getline(mnist, line);
				std::istringstream s(line);
				std::getline(s, item, ',');

				//Gets input layer from MNIST
				inputLayer->label = stoi(item);
				while (std::getline(s, item, ',')) {
					inputLayer->data[j][i] = stof(item) / 255;
					j++;
					if (j == 28) {
						i++;
						j = 0;
					}
				}

				//Network input returning training output
				runImage(inputLayer, hiddenLayer, outputLayer, trainingOutput, false);
				hold += trainingOutput[7960];
				correctResults += trainingOutput[7961];
			}
			std::cout << "\nImages Identified Correctly: " << correctResults << "/" << 10000;
			std::cout << "\nPress enter to continue...";
			std::cin.ignore();
			std::cin.get();
			//Close
			mnist.close();
		}
	}

	//SAVE NEW DATA
	std::ofstream fout;
	fout.open("weights+biases.csv", std::ofstream::out | std::ofstream::trunc);
	for (int i = 0; i < 10; i++) {
		for (int j = 0; j < 785; j++) {
			fout << hiddenLayer[i][j] << ",";
		}
		fout << "\n";
	}
	for (int i = 0; i < 10; i++) {
		for (int j = 0; j < 11; j++) {
			fout << outputLayer[i][j] << ",";
		}
		fout << "\n";
	}

	fin.close();

	return 0;
}

Image* drawNumber(bool label, Image* finalImage)
{
	// Create window
	SDL_Window* window = SDL_CreateWindow(
		"MNIST Number Recognition",
		560, 560,
		SDL_WINDOW_RESIZABLE
	);

	if (!window)
	{
		printf("Failed to create window: %s\n", SDL_GetError());
		return finalImage;
	}

	// Create renderer
	SDL_Renderer* renderer = SDL_CreateRenderer(window, nullptr);

	if (!renderer)
	{
		printf("Failed to create renderer: %s\n", SDL_GetError());
		SDL_DestroyWindow(window);
		return finalImage;
	}

	SDL_Event event;

	// Logic variables
	bool running = true;
	bool mouseDown = false;
	float mX = 0, mY = 0;

	// Create 28×28 pixel pad
	Pixel drawingPad[28][28];
	for (int x = 0; x < 28; x++)
	{
		for (int y = 0; y < 28; y++)
		{
			drawingPad[x][y].innit(x * 20, y * 20);
		}
	}

	// Main loop
	while (running)
	{
		// Poll events
		while (SDL_PollEvent(&event))
		{
			// Window close
			if (event.type == SDL_EVENT_QUIT)
			{
				for (int x = 0; x < 28; x++)
				{
					for (int y = 0; y < 28; y++)
					{
						finalImage->data[x][y] = drawingPad[x][y].v;
					}
				}
				running = false;
			}

			// Mouse button pressed
			if (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN &&
				event.button.button == SDL_BUTTON_LEFT)
			{
				mouseDown = true;
			}

			// Mouse button released
			if (event.type == SDL_EVENT_MOUSE_BUTTON_UP &&
				event.button.button == SDL_BUTTON_LEFT)
			{
				mouseDown = false;
			}
		}

		// Mouse position
		SDL_GetMouseState(&mX, &mY);

		// Only draw inside the pad
		if (mouseDown && mX < 560 && mY < 560)
		{
			int tX = mX / 20;
			int tY = mY / 20;

			drawingPad[tX][tY].shade(mX, mY);

			// Adjacent strokes
			if (tX + 1 < 28) drawingPad[tX + 1][tY].shade(mX, mY);
			if (tX - 1 >= 0) drawingPad[tX - 1][tY].shade(mX, mY);
			if (tY + 1 < 28) drawingPad[tX][tY + 1].shade(mX, mY);
			if (tY - 1 >= 0) drawingPad[tX][tY - 1].shade(mX, mY);
		}

		// Render frame
		SDL_SetRenderDrawColor(renderer, 100, 150, 230, 255);
		SDL_RenderClear(renderer);

		// Draw pixels
		for (int x = 0; x < 28; x++)
		{
			for (int y = 0; y < 28; y++)
			{
				drawingPad[x][y].render(renderer);
			}
		}

		// Present frame
		SDL_RenderPresent(renderer);

		SDL_Delay(10);
	}

	// Cleanup
	SDL_DestroyRenderer(renderer);
	SDL_DestroyWindow(window);

	if (label)
	{
		std::cout << "Label image: ";
		std::cin >> finalImage->label;
	}

	return finalImage;
}

double sig(double x) {
	return 0.5 * (x / (1 + abs(x)) + 1);
}

double sig_prime(double x) {
	return sig(x) * (1 - sig(x));
}

void softmax(const double input[10], double output[10]) {
	double maxInput = input[0];
	for (int i = 1; i < 10; ++i) {
		if (input[i] > maxInput) maxInput = input[i];
	}

	double sum = 0.0;
	for (int i = 0; i < 10; ++i) {
		output[i] = std::exp(input[i] - maxInput);
		sum += output[i];
	}

	for (int i = 0; i < 10; ++i) {
		output[i] = std::round((output[i] / sum) * 1000.0) / 1000.0;
	}
}

double leakyrelu(double x) {
	return std::fmax(RELU_ALPHA * x, x);
}

double leakyrelu_prime(double x) {
	return (x > 0.0 || std::signbit(x) == 0) ? 1.0 : RELU_ALPHA;
}

double wb_innit(int x) {
	return ((double)rand() / RAND_MAX * 2.0 - 1.0) * sqrt(2.0 / x);
}

std::ifstream& goToLine(std::ifstream& file, unsigned int num)
{
	file.seekg(std::ios::beg);
	for (unsigned int i = 0; i < num - 1; ++i)
		file.ignore(std::numeric_limits<std::streamsize>::max(), '\n');

	return file;
}

void resetWeightsAndBiases(float hiddenLayer[10][785], float outputLayer[10][11]) {
	for (int i = 0; i < 10; i++) {
		for (int j = 0; j < 785; j++) {
			hiddenLayer[i][j] = wb_innit(784);
		}
	}
	for (int i = 0; i < 10; i++) {
		for (int j = 0; j < 11; j++) {
			outputLayer[i][j] = wb_innit(10);
		}
	}
	std::cout << "Weights and biases have been reset.\nPress enter to continue...";
	std::cin.ignore();
	std::cin.get();
}

void runImage(Image* inputLayer, float hiddenLayer[10][785], float outputLayer[10][11], std::array<float, 7962>& NegGrdofCost, bool doOutput) {

	float aTwo[10] = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
	float aOne[10] = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
	float iTwo[10] = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
	float iOne[10] = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
	float NegGrdofHidden[10] = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };

	//STEPS FOR FORWARD PASS OF NETWORK
	//(1) Multiply each input by each hidden layer weight 
	//(2) Add its bias
	//(3) Convert it to a range between 0 and 1 using sigmoid function
	//(4) Repeat for output layer

	//1
	for (int i = 0; i < 10; i++) {
		int n = 0;
		for (int j = 0; j < 28; j++) {
			for (int k = 0; k < 28; k++) {
				n++;
				iOne[i] += inputLayer->data[j][k] * hiddenLayer[i][n];
			}
		}
		//2
		iOne[i] += hiddenLayer[i][784];
		//3
		aOne[i] = sig(iOne[i]);
	}
	//4
	for (int i = 0; i < 10; i++) {
		for (int j = 0; j < 10; j++) {
			iTwo[i] += aOne[j] * outputLayer[i][j];
		}
		iTwo[i] += outputLayer[i][10];
		aTwo[i] = sig(iTwo[i]);
	}

	//finds highest
	int max = 0;
	float chance = 0;
	for (int i = 1; i < 10; i++) {
		if (aTwo[max] < aTwo[i])
			max = i;
		chance += aTwo[i];
	}
	chance = aTwo[max] / chance;

	//OUTPUT
	if (doOutput) {
		for (int i = 0; i < 10; i++) {
			std::cout << aTwo[i] << " ";
		}
		std::cout << std::endl << floorf(chance * 100) << "% Chance your drawing was a " << max;
		std::cout << "\nPress enter to continue...";
		std::cin.ignore();
		std::cin.get();
	}


	//STEPS FOR BACKWARDS PASS OF NETWORK

	float totalCost = 0;
	int n = 0;

	for (int i = 0; i < 10; i++) {
		float target = (i == inputLayer->label);
		float EoverO = -(target - aTwo[i]);
		float OoverI = sig_prime(iTwo[i]);
		totalCost += 0.5 * pow((target - aTwo[i]), 2);
		for (int j = 0; j < 10; j++) {
			float IoverW = aOne[j];
			n++;
			//effectOfWeight
			NegGrdofCost[7849 + n] += IoverW * EoverO * OoverI;
			NegGrdofHidden[i] += (OoverI * EoverO) * outputLayer[i][j];
		}
		n++;
		//effectOfBias
		NegGrdofCost[7849 + n] += OoverI * EoverO;
	}

	n = 0;

	for (int i = 0; i < 10; i++) {
		float target = (i == inputLayer->label);
		float EoverO = NegGrdofHidden[i];
		float OoverI = sig_prime(iOne[i]);
		totalCost += 0.5 * pow((target - aTwo[i]), 2);
		for (int j = 0; j < 28; j++) {
			for (int k = 0; k < 28; k++) {
				float IoverW = inputLayer->data[j][k];
				//effectOfWeight
				NegGrdofCost[n] += IoverW * EoverO * OoverI;
				n++;
			}
		}
		//effectOfBias
		NegGrdofCost[n] += OoverI * EoverO;
		n++;
	}
	NegGrdofCost[7960] = totalCost;
	NegGrdofCost[7961] = (max == inputLayer->label);
}
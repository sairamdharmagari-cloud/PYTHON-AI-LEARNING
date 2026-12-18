import random

# Generate a random number between 1 and 100
secret_number = random.randint(1, 100)

attempts = 0

print("Welcome to the Guess the Number Game!")
print("Guess a number between 1 and 100.")

while True:
    guess = int(input("Enter your guess: "))

    attempts += 1

    if guess > secret_number:
        print("Too high! Try again.")

    elif guess < secret_number:
        print("Too low! Try again.")

    else:
        print("Congratulations! You guessed correctly.")
        print("The secret number was:", secret_number)
        print("Total tries:", attempts)
        break
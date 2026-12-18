# Student Marks Analysis using Lists

students = []
marks = []

# Get names and marks of 10 students
for i in range(10):
    name = input("Enter student name: ")
    mark = float(input("Enter student marks: "))

    students.append(name)
    marks.append(mark)

# Calculate class average
average = sum(marks) / len(marks)

# Find highest and lowest marks
highest = max(marks)
lowest = min(marks)

# Find topper and lowest scorer
print("\n----- Student Marks Analysis -----")

print("\nTopper(s):")
for i in range(10):
    if marks[i] == highest:
        print(students[i], "-", marks[i])

print("\nLowest Scorer(s):")
for i in range(10):
    if marks[i] == lowest:
        print(students[i], "-", marks[i])

# Display class average
print("\nClass Average:", round(average, 2))

# Count students above average
above_average = 0

for mark in marks:
    if mark > average:
        above_average += 1

print("Students scoring above average:", above_average)
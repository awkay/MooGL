/*
 * Copyright (C) Michael Larson on 1/6/2022
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * hash_table.h
 * MGL
 *
 */

#ifndef hash_table_h
#define hash_table_h

#include "glcorearb.h"

// smallest table we hand out
#define HASH_TABLE_MIN_SIZE 32

#include <pthread.h>

typedef struct {
    GLuint name;
    void *data;
} HashObj;

typedef struct {
    size_t size;
    GLuint current_name;
    HashObj *keys;

    // Names of deleted objects, waiting to be handed out again. Without this
    // the table only ever grows: an app that creates and deletes objects in a
    // loop keeps pushing current_name up and the keys array along with it.
    GLuint *free_names;
    size_t  free_count;
    size_t  free_capacity;

    // set for a table that contexts on several threads share
    pthread_mutex_t *lock;
} HashTable;

HashTable *createHashTable(GLuint size);
void initHashTable(HashTable *ptr, GLuint size);
GLuint getNewName(HashTable *table);
void releaseHashName(HashTable *table, GLuint name);
bool isFreeName(HashTable *table, GLuint name);
void insertHashElement(HashTable *table, GLuint name, void *data);
void *searchHashTable(HashTable *table, GLuint name);
void deleteHashElement(HashTable *table, GLuint name);
// takes the object out without giving its name back to this table, for an
// object whose name comes from another table's set
void removeHashElement(HashTable *table, GLuint name);

#endif /* hash_table_h */
